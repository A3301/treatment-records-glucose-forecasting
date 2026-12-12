"""treatment-aware runner (the analysis plan, frozen as analysis-plan-v1).

  python src/treatment/run_treatment_hybrid.py --train full            hybrid variants: full no_insulin neural_ode no_agi no_hyper
                                                   no_macro physio_ins full_pk067 full_pk150
  python src/treatment/run_treatment_hybrid.py --train xgb ...          persist linear ridge xgb catboost lstm xgb_pk
  python src/treatment/run_treatment_hybrid.py --eval                   -> results/treatment/*.csv
Predictions: results/preds/treatment/{model}.npz (pred = S1 cold start; pred_s2 = S2 day-0 context; pred_seed0).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / "baselines"))
from dataset import ROOT, Standardizer, Windows, inner_split, load  # noqa: E402
from experiment_log import log, set_threads  # noqa: E402
import metrics as M  # noqa: E402
from model_hybrid import Scaler, context_summary, person_static, predict, train_model, window_ctx  # noqa: E402
from treatment_hybrid_model import HybridM2  # noqa: E402
from physiology import meal_events  # noqa: E402
from run_hybrid_search import horizon_errors, no_wearables, tab_features  # noqa: E402

OUTP = ROOT / "results/preds/treatment"
RES = ROOT / "results/treatment"
FEAT = ROOT / "data/processed/m2_features.parquet"
NPZ = ROOT / "data/processed/m2_inputs.npz"
FOLDS = ROOT / "configs/folds_shanghai.json"
STATIC = ("Age", "BMI", "sex_m", "duration")
INS_COLS = (["long_daily_iu", "pump_rate_iuh", "min_since_bolus", "meal_dose_iu"]
            + [f"{c}_iu_{h}h" for c in ("rapid", "regular", "nph") for h in (1, 3, 6)]
            + [f"drug_{d}" for d in ("agi", "biguanide", "sulfonylurea", "glinide", "dpp4", "sglt2", "glp1ra", "tzd")]
            + ["agi_now"])
PK_IDX = {"pk_t0": 144, "pk_30": 168, "pk_60": 192, "pk_90": 216, "pk_120": 240}
HYBRID = ["full", "no_insulin", "neural_ode", "no_agi", "no_hyper", "no_macro", "physio_ins", "full_pk067", "full_pk150"]
OTHER = ["persist", "linear", "ridge", "xgb", "catboost", "lstm", "xgb_pk"]
H6 = ["persist", "linear", "ridge", "xgb", "catboost", "lstm", "neural_ode"]
CFG_FROM_FULL = {"no_agi", "no_hyper", "no_macro", "physio_ins", "full_pk067", "full_pk150"}
LABELS = {"full": "Proposed (insulin-aware hybrid)", "no_insulin": "Proposed without insulin/drug inputs",
          "neural_ode": "Neural ODE (no physics)", "no_agi": "Ablation: no AGI factor", "no_hyper": "Ablation: no hypernetwork",
          "no_macro": "Ablation: no meal macros", "physio_ins": "Insulin-aware physiology only",
          "full_pk067": "Sensitivity: t_max x0.67", "full_pk150": "Sensitivity: t_max x1.5",
          "persist": "Persistence", "linear": "Linear extrapolation", "ridge": "Ridge", "xgb": "XGBoost",
          "catboost": "CatBoost", "lstm": "LSTM", "xgb_pk": "XGBoost + PK features"}
CLIP = (40.0, 400.0)


# ----------------------------------------------------------------------------- data
def load_m2(pk_scale: float | None = None, cohort: str = "t2dm"):
    t1 = cohort == "t1dm"
    w = no_wearables(load("shanghai_t1dm" if t1 else "shanghai", sensor="libre"))
    F = pd.read_parquet(ROOT / "data/processed/m2_t1dm_features.parquet" if t1 else FEAT)
    assert (F.sid.values == w.meta.sid.values).all() and (F.meal_idx.values == w.meta.meal_idx.values).all()
    a = np.load(ROOT / "data/processed/m2_t1dm_inputs.npz" if t1 else NPZ)
    exo, agi = a["exo"], a["agi"]
    if pk_scale is not None:
        exo = exo_scaled(w, pk_scale)
    meta = w.meta.copy()
    for c in INS_COLS + ["duration", "regimen", "lookback_incomplete", "m2_eligible"]:
        meta[c] = F[c].values
    for k, j in PK_IDX.items():
        meta[k] = exo[:, j]
    meta["pk_mean120"] = exo[:, 144:].mean(1)
    meta["person"] = meta.person.astype(str)
    w = Windows(meta, w.hist_g, w.hist_hr, w.hist_act, w.tgt_g, w.tgt_mask)
    keep = np.flatnonzero(meta.m2_eligible.to_numpy(bool))
    w = w.subset(keep)
    folds = {} if t1 else json.loads(FOLDS.read_text())
    return w, exo[keep].astype(np.float32), agi[keep].astype(np.float32), w.meta.person.map(folds).to_numpy()


def exo_scaled(w, scale):
    """Exogenous insulin with all t_max multiplied by `scale` (sensitivity analysis 2); cached."""
    f = ROOT / f"data/processed/m2_exo_pk{int(round(scale * 100)):03d}.npy"
    if f.exists():
        return np.load(f)
    import insulin_pk as PK
    import treatment_inputs
    pk = PK.load_pk()
    for c in PK.COMPONENTS:
        pk[f"tmax_{c}"] *= scale
    taus = PK.class_taus(pk)
    E = pd.read_parquet(treatment_inputs.EVENTS)
    exo, _, _ = treatment_inputs.window_inputs(w.meta, E, treatment_inputs.clinical(), pk, taus)
    np.save(f, exo)
    return exo


def base_variant(v):
    return "full" if v.startswith("full_pk") else v


class BuilderM2:
    """Tensors for HybridM2; all scalers fitted on the given training windows only."""

    def __init__(self, wtr, variant):
        self.v = base_variant(variant)
        self.ins = self.v != "no_insulin"
        self.ss = Scaler().fit(person_static(wtr, STATIC))
        self.sc = Scaler().fit(context_summary(wtr, 1))
        self.sw = Scaler().fit(self.win(wtr))

    def win(self, w):
        X = window_ctx(w, use_activity=False, use_hr=False)
        if self.v == "no_macro":
            X[["carbs", "fat", "protein", "fiber", "kcal"]] = 0.0
        if self.ins:
            X = pd.concat([X, w.meta[INS_COLS].reset_index(drop=True).astype(float)], axis=1)
        return X

    def __call__(self, w, exo, agi, n_days=1, ds="shanghai"):
        ev, evm = meal_events(w.meta, ds, ROOT)
        if self.v == "no_macro":
            ev[..., 1:] = 0.0
        cs = context_summary(w, n_days)
        cold = cs.copy(); cold.loc[:, :] = np.nan; cold["c_avail"] = 0.0
        z = lambda a: torch.zeros(a.shape, dtype=torch.float32)  # noqa: E731
        exo_t = torch.tensor(exo) if self.ins else z(exo)
        agi_t = torch.tensor(agi) if (self.ins and self.v != "no_agi") else z(agi)
        return dict(xs=self.ss(person_static(w, STATIC)), xc=self.sc(cs), xc_cold=self.sc(cold), xw=self.sw(self.win(w)),
                    hg=torch.tensor(w.hist_g), hm=torch.tensor(~np.isnan(w.hist_g)), ev=torch.tensor(ev),
                    evm=torch.tensor(evm), exo=exo_t, agi=agi_t,
                    y=torch.tensor(np.nan_to_num(w.tgt_g)), m=torch.tensor(w.tgt_mask).float())


def person_inner(wtr):
    persons = wtr.meta.person.to_numpy()
    tr_p, va_p = inner_split(sorted(set(persons)), seed=0)
    return np.flatnonzero(np.isin(persons, tr_p)), np.flatnonzero(np.isin(persons, va_p))


# ----------------------------------------------------------------------------- hybrid
def fit_hybrid(wtr, exo, agi, variant, k, fixed_cfg=None, seeds=(0, 1, 2), n_configs=6, max_epochs=40, patience=6):
    from run_hybrid import sample_configs
    ii, iv = person_inner(wtr)
    wi, wv = wtr.subset(ii), wtr.subset(iv)
    B = BuilderM2(wi, variant)
    Ti, Tv = B(wi, exo[ii], agi[ii]), B(wv, exo[iv], agi[iv])
    dims = (Ti["xs"].shape[1], Ti["xc"].shape[1], Ti["xw"].shape[1])
    mv = base_variant(variant)
    best = (np.inf, fixed_cfg)
    cfgs = [] if fixed_cfg is not None else sample_configs(n_configs, np.random.default_rng(2000 + k))
    for cfg in cfgs:
        _, vl, ep = train_model(HybridM2(*dims, cfg, mv), Ti, Tv, cfg, seed=0, max_epochs=max_epochs, patience=patience)
        print(f"   cfg val_rmse={vl:.2f} ep={ep} {cfg}", flush=True)
        if vl < best[0]:
            best = (vl, cfg)
    models, vls = [], []
    for s in seeds:
        m, vl, _ = train_model(HybridM2(*dims, best[1], mv), Ti, Tv, best[1], seed=s, max_epochs=max_epochs,
                               patience=patience)
        models.append(m); vls.append(vl)
    if fixed_cfg is not None:
        best = (float(np.mean(vls)), fixed_cfg)
    return models, B, best


@torch.no_grad()
def params_of(models, T):
    out = []
    for m in models:
        m.eval()
        b = dict(T); b["xc"] = b["xc_cold"]
        P, _ = m.person_params(b["xs"], b["xc"], b["xw"], b["hg"])
        out.append({k: v.numpy() for k, v in P.items()})
    return {k: np.mean([o[k] for o in out], 0) for k in out[0]}


def train_hybrid(v):
    pk_scale = {"full_pk067": 0.67, "full_pk150": 1.5}.get(v)
    w, exo, agi, fold = load_m2(pk_scale)
    seeds = (0,) if pk_scale else (0, 1, 2)
    fixed = {}
    if v in CFG_FROM_FULL:
        while not (OUTP / "full.npz").exists():      # parallel jobs: wait for the full model's per-fold configs
            time.sleep(300)
        fixed = {d["fold"]: d["cfg"] for d in json.loads(str(np.load(OUTP / "full.npz")["extra"]))["info"]}
    N = len(w)
    P1, P2, P0 = (np.full_like(w.tgt_g, np.nan) for _ in range(3))
    params, info = [], []
    t0, c0 = time.time(), time.process_time()
    for k in range(5):
        tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        wtr, wte = w.subset(tr), w.subset(te)
        models, B, best = fit_hybrid(wtr, exo[tr], agi[tr], v, k, fixed_cfg=fixed.get(k), seeds=seeds)
        T = B(wte, exo[te], agi[te], n_days=1)
        preds = [predict(m, T, cold=True) for m in models]
        P1[te] = np.mean(preds, 0); P0[te] = preds[0]
        evr = wte.meta.day.to_numpy() >= 1
        P2[te[evr]] = np.mean([predict(m, T, cold=False) for m in models], 0)[evr]
        pp = pd.DataFrame(params_of(models, T)); pp.insert(0, "sid", wte.meta.sid.values)
        pp.insert(1, "person", wte.meta.person.values); pp.insert(2, "meal_idx", wte.meta.meal_idx.values)
        params.append(pp)
        info.append(dict(fold=k, val_rmse=round(best[0], 2), cfg=best[1]))
        print(f"{v} fold {k} done: val {best[0]:.2f} ({time.time() - t0:.0f}s)", flush=True)
    save(v, w, P1, dict(info=info), pred_s2=P2, pred_seed0=P0)
    pd.concat(params).to_csv(OUTP / f"{v}_params.csv", index=False)
    return w, P1, t0, c0, info


# ----------------------------------------------------------------------------- comparators
def tab_frame(w, pk=False):
    X = tab_features(w).reset_index(drop=True)
    X["duration"] = w.meta.duration.to_numpy(float)
    X = pd.concat([X, w.meta[INS_COLS].reset_index(drop=True).astype(float)], axis=1)
    if pk:
        for c in list(PK_IDX) + ["pk_mean120"]:
            X[c] = w.meta[c].to_numpy(float)
    return X


def run_tab(kind, wtr, wte, n_threads, k, pk=False):
    from run_tabular import fill_targets, fit_predict, masked_rmse, sample_configs
    cfgs = sample_configs(kind, np.random.default_rng(3000 + k))
    if kind == "cat":
        cfgs = cfgs[:10]
    ii, iv = person_inner(wtr)
    Xall = tab_frame(wtr, pk)
    g0 = wtr.hist_g[:, -1:]
    Yfill = fill_targets(np.nan_to_num(wtr.tgt_g - g0), wtr.tgt_mask)
    best = (np.inf, None)
    for cfg in cfgs:
        st = Standardizer().fit(Xall.iloc[ii])
        P = fit_predict(kind, cfg, st.transform(Xall.iloc[ii]), Yfill[ii], st.transform(Xall.iloc[iv]), n_threads)
        r = masked_rmse(wtr.tgt_g[iv], np.clip(P + g0[iv], *CLIP), wtr.tgt_mask[iv])
        if r < best[0]:
            best = (r, cfg)
    st = Standardizer().fit(Xall)
    P = fit_predict(kind, best[1], st.transform(Xall), Yfill, st.transform(tab_frame(wte, pk)), n_threads)
    return np.clip(P + wte.hist_g[:, -1:], *CLIP), dict(fold=k, val_rmse=round(best[0], 2), cfg=best[1])


def run_lstm(wtr, wte, k):
    from run_neural import run
    swap = lambda w: Windows(w.meta.assign(sid=w.meta.person.values), w.hist_g, w.hist_hr, w.hist_act,  # noqa: E731
                             w.tgt_g, w.tgt_mask)   # person-level inner split inside run()
    P, sstd, cfg, vr, eps = run("lstm", swap(wtr), swap(wte), False, tuple(STATIC) + tuple(INS_COLS), 100 + k)
    return P, dict(fold=k, val_rmse=round(vr, 2), seed_std=round(float(sstd), 2), cfg=cfg, epochs=eps)


def train_other(model, n_threads):
    w, exo, agi, fold = load_m2()
    t0, c0 = time.time(), time.process_time()
    P = np.full_like(w.tgt_g, np.nan)
    info = []
    if model == "persist":
        P = np.repeat(w.hist_g[:, -1:], 24, axis=1)
    elif model == "linear":
        from run_tabular import linear_extrap
        P = linear_extrap(w)
    else:
        for k in range(5):
            tr, te = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            if model == "lstm":
                P[te], inf = run_lstm(w.subset(tr), w.subset(te), k)
            else:
                kind = {"ridge": "ridge", "xgb": "xgb", "catboost": "cat", "xgb_pk": "xgb"}[model]
                P[te], inf = run_tab(kind, w.subset(tr), w.subset(te), n_threads, k, pk=model == "xgb_pk")
            info.append(inf)
            print(f"{model} fold {k} done ({time.time() - t0:.0f}s)", flush=True)
    save(model, w, P, dict(info=info))
    return w, P, t0, c0, info


def save(model, w, P, extra, **more):
    OUTP.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUTP / f"{model}.npz", pred=P, sid=w.meta.sid.to_numpy().astype(str),
                        meal_idx=w.meta.meal_idx.to_numpy(), extra=json.dumps(extra, default=str), **more)


def train(model, n_threads):
    w, P, t0, c0, info = train_hybrid(model) if model in HYBRID else train_other(model, n_threads)
    ok, p, y = horizon_errors(w, P, 60)
    log(f"TRT-{model}", 8, "src/treatment/run_treatment_hybrid.py", dict(model=model, plan="analysis-plan-v1"),
        "0,1,2" if model in HYBRID or model == "lstm" else "0", time.time() - t0, time.process_time() - c0,
        dict(n_windows=int(ok.sum())), json.dumps(info, default=str)[:1500])
    print(f"{model}: done ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- evaluation
def populations(w):
    ins = w.meta.person_insulin.astype(bool).to_numpy()
    lb = w.meta.lookback_incomplete.astype(bool).to_numpy()
    return {"insulin": ins, "no_insulin": ~ins, "all": np.ones(len(w), bool), "insulin_lookback24": ins & ~lb}


def native(w, P, h):
    ok, p, y = horizon_errors(w, P, h)
    return ok, p, y


def event_metrics(w, P, sel, thr, above):
    """Events within 120 min on native readings; false alarms per person-day."""
    m = w.tgt_mask & sel[:, None] & ~np.isnan(P)
    rows = m.any(1)
    r = M.events(w.tgt_g[rows], P[rows], m[rows], thr=thr, above=above)
    Yo = np.where(m[rows], w.tgt_g[rows], np.nan); Po = np.where(m[rows], P[rows], np.nan)
    with np.errstate(all="ignore"):
        te = (np.nanmax(Yo, 1) > thr) if above else (np.nanmin(Yo, 1) < thr)
        pe = (np.nanmax(Po, 1) > thr) if above else (np.nanmin(Po, 1) < thr)
    # person-days: whole 24-h days since the record start (meta.day is fractional). Fixed 24.11.2026 after the
    # internal review : the fractional value made every window its own "day".
    dd = w.meta.loc[rows, ["person", "sid"]].copy(); dd["d"] = np.floor(w.meta.loc[rows, "day"].to_numpy(float))
    pdays = dd.drop_duplicates().shape[0]
    r["false_alarms_per_person_day"] = float((pe & ~te).sum() / max(pdays, 1))
    return r


def hypo_boot(w, Pa, Pb, sel, n_boot=2000, seed=0):
    """Person bootstrap CI of sensitivity(a) - sensitivity(b) and false-alarm/person-day difference (hypo < 70)."""
    m = w.tgt_mask & sel[:, None]
    rows = np.flatnonzero(m.any(1))
    Yo = np.where(m[rows], w.tgt_g[rows], np.nan)
    te = np.nanmin(Yo, 1) < 70
    pa = np.nanmin(np.where(m[rows], Pa[rows], np.nan), 1) < 70
    pb = np.nanmin(np.where(m[rows], Pb[rows], np.nan), 1) < 70
    per = w.meta.person.to_numpy()[rows]
    day_key = (w.meta.sid.astype(str) + "|" + np.floor(w.meta.day.to_numpy(float)).astype(int).astype(str)).to_numpy()[rows]
    D = pd.DataFrame({"p": per, "te": te, "tpa": te & pa, "tpb": te & pb, "fpa": ~te & pa, "fpb": ~te & pb, "d": day_key})
    G = D.groupby("p").agg(te=("te", "sum"), tpa=("tpa", "sum"), tpb=("tpb", "sum"), fpa=("fpa", "sum"),
                           fpb=("fpb", "sum"), days=("d", "nunique"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(G), size=(n_boot, len(G)))
    A = {c: G[c].to_numpy()[idx].sum(1) for c in G.columns}
    with np.errstate(all="ignore"):
        ds = A["tpa"] / A["te"] - A["tpb"] / A["te"]
        df = A["fpa"] / A["days"] - A["fpb"] / A["days"]
    q = lambda x: (float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5)))  # noqa: E731
    return dict(n_events=int(te.sum()), sens_diff_ci=q(ds), fa_diff_ci=q(df))


def evaluate():
    w, exo, agi, fold = load_m2()
    avail = [m for m in HYBRID + OTHER if (OUTP / f"{m}.npz").exists()]
    preds, preds_s2, seed0 = {}, {}, {}
    for m in avail:
        z = np.load(OUTP / f"{m}.npz")
        assert (z["sid"] == w.meta.sid.to_numpy().astype(str)).all()
        preds[m] = z["pred"]
        if "pred_s2" in z:
            preds_s2[m] = z["pred_s2"]; seed0[m] = z["pred_seed0"]
    person = w.meta.person.to_numpy()
    pops = populations(w)
    RES.mkdir(parents=True, exist_ok=True)
    rows = []
    for pop, sel in pops.items():
        for m, P in preds.items():
            for h in M.HORIZONS:
                ok, p, y = native(w, P, h)
                ok &= sel
                if not ok.any():
                    continue
                rep = lambda a: a[:, None].repeat(24, 1)  # noqa: E731
                lo, hi = M.bootstrap_ci(rep(y), rep(np.nan_to_num(p)), rep(ok), person, h=60)
                r = dict(population=pop, model=m, label=LABELS[m], horizon=h, n_windows=int(ok.sum()),
                         n_persons=len(set(person[ok])), rmse=float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))),
                         rmse_lo=lo, rmse_hi=hi, mae=float(np.mean(np.abs(p[ok] - y[ok]))))
                if h == 60 and pop in ("insulin", "no_insulin"):
                    r.update(M.zones(y[ok], p[ok]))
                rows.append(r)
    R = pd.DataFrame(rows); R.to_csv(RES / "m2_results.csv", index=False)

    tests = []
    def compare(ref, comps, pop, family, h=60, P=preds):  # noqa: E306
        sel = pops[pop]
        pp, cols = {}, {}
        for m in [ref] + comps:
            ok, p, y = native(w, P[m], h)
            ok &= sel
            pp[m] = pd.DataFrame({"person": person[ok], "e2": (p[ok] - y[ok]) ** 2}).groupby("person").e2.mean() ** 0.5
            cols[m] = (ok, p, y)
        T = M.wilcoxon_holm(pp, ref)
        lo_, hi_, dif = [], [], []
        for c in T.comparator:
            ok = cols[ref][0] & cols[c][0]
            y = cols[ref][2]
            rep = lambda a: a[:, None].repeat(24, 1)  # noqa: E731
            lo, hi = M.bootstrap_diff_ci(rep(y), rep(np.nan_to_num(cols[ref][1])), rep(np.nan_to_num(cols[c][1])),
                                         rep(ok), person, h=60)
            dif.append(float(np.sqrt(np.mean((cols[ref][1][ok] - y[ok]) ** 2)) - np.sqrt(np.mean((cols[c][1][ok] - y[ok]) ** 2))))
            lo_.append(lo); hi_.append(hi)
        T["pooled_diff"], T["diff_lo"], T["diff_hi"] = dif, lo_, hi_
        T.insert(0, "horizon", h); T.insert(0, "population", pop); T.insert(0, "family", family); T.insert(0, "ref", ref)
        tests.append(T)

    if "full" in preds:
        for pop in ("insulin", "no_insulin", "insulin_lookback24"):
            for h in M.HORIZONS:
                if "no_insulin" in preds:
                    compare("full", ["no_insulin"], pop, "H5", h)
                h6 = [c for c in H6 if c in preds]
                if h6:
                    compare("full", h6, pop, "H6", h)
        desc = [c for c in ("no_agi", "no_hyper", "no_macro", "physio_ins", "xgb_pk") if c in preds]
        if desc:
            compare("full", desc, "insulin", "descriptive")
        sens = [c for c in ("full_pk067", "full_pk150") if c in seed0]
        if sens:
            compare("full", sens, "insulin", "pk_sensitivity_seed0", P={"full": seed0["full"], **{c: seed0[c] for c in sens}})
    if tests:
        pd.concat(tests).to_csv(RES / "m2_tests.csv", index=False)

    # S2 (descriptive): context day 0 vs cold, eval day >= 1
    s2 = []
    ev = w.meta.day.to_numpy() >= 1
    for m in preds_s2:
        for pop in ("insulin", "no_insulin"):
            sel = pops[pop] & ev
            for name, P in (("cold", preds[m]), ("context_day0", preds_s2[m])):
                ok, p, y = native(w, P, 60); ok &= sel
                s2.append(dict(model=m, population=pop, setting=name, n_windows=int(ok.sum()),
                               rmse60=float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))))
    pd.DataFrame(s2).to_csv(RES / "m2_s2.csv", index=False)

    # events (H7 + hyperglycaemia)
    ev_rows = []
    for pop in ("insulin", "no_insulin"):
        for m, P in preds.items():
            for thr, above, name in ((70.0, False, "hypo<70"), (180.0, True, "hyper>180")):
                ev_rows.append(dict(population=pop, model=m, event=name, **event_metrics(w, P, pops[pop], thr, above)))
    E = pd.DataFrame(ev_rows); E.to_csv(RES / "m2_events.csv", index=False)
    h7 = {}
    dd = [c for c in ("ridge", "xgb", "catboost", "lstm") if c in preds]
    if "full" in preds and dd:
        r60 = R[(R.population == "insulin") & (R.horizon == 60) & R.model.isin(dd)].set_index("model").rmse
        best_dd = r60.idxmin()
        h7 = dict(best_data_driven=best_dd, **hypo_boot(w, preds["full"], preds[best_dd], pops["insulin"]))
        h7["descriptive_only"] = h7["n_events"] < 30
    (RES / "m2_h7.json").write_text(json.dumps(h7, indent=1, default=str))
    h8()
    print(R[R.horizon == 60].pivot(index="label", columns="population", values="rmse").round(2).to_string())
    if tests:
        TT = pd.concat(tests)
        print(TT[TT.horizon == 60][["family", "population", "comparator", "n_persons", "median_diff", "ref_better_in",
                                     "p_holm", "pooled_diff", "diff_lo", "diff_hi"]].round(4).to_string(index=False))
    print("H7:", h7)


def h8():
    from scipy.stats import spearmanr
    f = OUTP / "full_params.csv"
    if not f.exists():
        return
    pr = pd.read_csv(f, dtype={"sid": str, "person": str})
    med = pr.groupby("person")[["s_ext", "sigma"]].median()
    import prepare_shanghai  # noqa: F401  (path)
    S = pd.read_excel(ROOT / "data/external/shanghai/raw/Shanghai_T2DM_Summary.xlsx")
    S["person"] = S["Patient Number"].astype(str).str.split("_").str[0]
    num = lambda c: pd.to_numeric(S[c], errors="coerce")  # noqa: E731
    C = pd.DataFrame({"person": S.person, "BMI": num("BMI (kg/m2)"), "TG": num("Triglyceride (mmol/L)"),
                      "HbA1c": num("HbA1c (mmol/mol)") / 10.929 + 2.15, "cpep_fast": num("Fasting C-peptide (nmol/L)"),
                      "cpep_2h": num("2-hour Postprandial C-peptide (nmol/L)")}).groupby("person").first()
    w, _, _, _ = load_m2()
    ins_p = set(w.meta.loc[w.meta.person_insulin.astype(bool), "person"])
    D = med.join(C, how="inner")
    plan = [("s_ext", "BMI", -1, True), ("s_ext", "TG", -1, True), ("s_ext", "HbA1c", -1, True),
            ("sigma", "cpep_fast", 1, False), ("sigma", "cpep_2h", 1, False)]
    rows = []
    for p, c, sign, only_ins in plan:
        j = D[D.index.isin(ins_p)] if only_ins else D
        j = j[[p, c]].dropna()
        rho, pv = spearmanr(j[p], j[c])
        rows.append(dict(param=p, clinical=c, expected_sign=sign, population="insulin" if only_ins else "all",
                         n=len(j), rho=float(rho), p=float(pv)))
    T = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m, run, adj = len(T), 0.0, []
    for k, pv in enumerate(T.p):
        run = max(run, min(1.0, (m - k) * pv)); adj.append(run)
    T["p_holm"] = adj
    T["supports"] = (T.p_holm < 0.05) & (np.sign(T.rho) == T.expected_sign)
    T.to_csv(RES / "m2_h8_spearman.csv", index=False)
    D.to_csv(RES / "m2_h8_person_params.csv")
    print(T.round(4).to_string(index=False))


# ----------------------------------------------------------------------------- additional analysis 1: ShanghaiT1DM transfer
T1_OUT = OUTP / "t1dm"
T1_MODELS = ["full", "no_insulin", "neural_ode", "persist", "linear", "ridge", "xgb", "catboost", "lstm"]


def train_t1dm(model, n_threads):
    """Train on all eligible T2D windows (tuning on the T2D person-level inner split), test cold on T1DM."""
    w, exo, agi, _ = load_m2()
    wt, exo_t, agi_t, _ = load_m2(cohort="t1dm")
    t0, c0 = time.time(), time.process_time()
    info = {}
    if model in ("full", "no_insulin", "neural_ode"):
        ms, B, best = fit_hybrid(w, exo, agi, model, 9)
        P = np.mean([predict(m, B(wt, exo_t, agi_t, ds="shanghai_t1dm"), cold=True) for m in ms], 0)
        info = dict(val_rmse=round(best[0], 2), cfg=best[1])
    elif model == "persist":
        P = np.repeat(wt.hist_g[:, -1:], 24, axis=1)
    elif model == "linear":
        from run_tabular import linear_extrap
        P = linear_extrap(wt)
    elif model == "lstm":
        P, info = run_lstm(w, wt, 9)
    else:
        kind = {"ridge": "ridge", "xgb": "xgb", "catboost": "cat"}[model]
        P, info = run_tab(kind, w, wt, n_threads, 9)
    T1_OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(T1_OUT / f"{model}.npz", pred=P, sid=wt.meta.sid.to_numpy().astype(str),
                        meal_idx=wt.meta.meal_idx.to_numpy(), extra=json.dumps(info, default=str))
    log(f"TRT-T1DM-{model}", 8, "src/treatment/run_treatment_hybrid.py", dict(model=model, test="shanghai_t1dm", plan="additional analysis 1"),
        "0,1,2" if model in ("full", "no_insulin", "neural_ode", "lstm") else "0", time.time() - t0,
        time.process_time() - c0, dict(n_windows=len(wt)), json.dumps(info, default=str)[:1000])
    print(f"t1dm {model}: done ({time.time() - t0:.0f}s)", flush=True)


def evaluate_t1dm():
    from scipy.stats import wilcoxon
    wt, _, _, _ = load_m2(cohort="t1dm")
    person = wt.meta.person.to_numpy()
    preds = {m: np.load(T1_OUT / f"{m}.npz")["pred"] for m in T1_MODELS if (T1_OUT / f"{m}.npz").exists()}
    rows, tests = [], []
    rep = lambda a: a[:, None].repeat(24, 1)  # noqa: E731
    for m, P in preds.items():
        for h in M.HORIZONS:
            ok, p, y = horizon_errors(wt, P, h)
            lo, hi = M.bootstrap_ci(rep(y), rep(np.nan_to_num(p)), rep(ok), person, h=60)
            rows.append(dict(model=m, label=LABELS[m], horizon=h, n_windows=int(ok.sum()), n_persons=len(set(person[ok])),
                             rmse=float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2))), rmse_lo=lo, rmse_hi=hi))
    if "full" in preds:
        okf, pf, y = horizon_errors(wt, preds["full"], 60)
        for c in [m for m in preds if m != "full"]:
            okc, pc, _ = horizon_errors(wt, preds[c], 60)
            ok = okf & okc
            a = pd.DataFrame({"p": person[ok], "e": (pf[ok] - y[ok]) ** 2}).groupby("p").e.mean() ** 0.5
            b = pd.DataFrame({"p": person[ok], "e": (pc[ok] - y[ok]) ** 2}).groupby("p").e.mean() ** 0.5
            lo, hi = M.bootstrap_diff_ci(rep(y), rep(np.nan_to_num(pf)), rep(np.nan_to_num(pc)), rep(ok), person, h=60)
            tests.append(dict(comparator=c, n_persons=len(a), median_diff=float((a - b).median()),
                              ref_better_in=int((a < b).sum()), p_unadjusted=float(wilcoxon(a, b)[1]),
                              pooled_diff=float(np.sqrt(np.mean((pf[ok] - y[ok]) ** 2)) - np.sqrt(np.mean((pc[ok] - y[ok]) ** 2))),
                              diff_lo=lo, diff_hi=hi))
    (RES / "t1dm").mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows); R.to_csv(RES / "t1dm/t1dm_results.csv", index=False)
    T = pd.DataFrame(tests); T.to_csv(RES / "t1dm/t1dm_tests.csv", index=False)
    print(R[R.horizon == 60].round(2).to_string(index=False)); print(T.round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="*", default=[])
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--t1dm-train", nargs="*", default=[])
    ap.add_argument("--t1dm-eval", action="store_true")
    a = ap.parse_args()
    n = set_threads()
    for m in a.t1dm_train:
        if (T1_OUT / f"{m}.npz").exists():
            print(f"t1dm {m}: exists, skipped", flush=True)
            continue
        train_t1dm(m, n)
    if a.t1dm_eval:
        evaluate_t1dm()
    for m in a.train:
        if (OUTP / f"{m}.npz").exists():
            print(f"{m}: exists, skipped", flush=True)
            continue
        train(m, n)
    if a.eval:
        evaluate()


if __name__ == "__main__":
    main()
