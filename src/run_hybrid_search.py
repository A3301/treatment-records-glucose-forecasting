"""S4: second external validation on ShanghaiT2DM (the analysis plan, additional analysis 10; frozen as
a frozen analysis plan before any model was run on these data).

Training: all 45 CGMacros persons, Libre windows (alignment/eligibility as sensitivity §8.1), features shared with
ShanghaiT2DM: CGM history, macros (+ missing flags), time of day, previous-meal features, static age/sex/BMI.
No HR, no activity (absent in ShanghaiT2DM). Tuning only on the person-level inner split of CGMacros
(same budgets as S3: hybrid 6, tabular 20, LSTM 20 configurations; hybrid and LSTM 3 seeds).
Test: data/processed/shanghai_windows (src/prepare_shanghai.py), cold start.

  python src/run_hybrid_search.py --train [--models ...]   -> results/preds/s4/{model}.npz
  python src/run_hybrid_search.py --eval                   -> results/s4/*.csv
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "baselines"))
from dataset import ROOT, Standardizer, Windows, inner_split, load, tabular  # noqa: E402
from experiment_log import PRED, log, set_threads  # noqa: E402
import metrics as M  # noqa: E402

MODELS = ["persist", "linear", "ridge_cgm", "xgb", "catboost", "lstm", "physio_pop", "neural_ode", "full"]
DESCRIPTIVE = ["ctxmod"]   # additional analysis 11: outside the Holm family, unadjusted descriptive comparison
STATIC = ("Age", "BMI", "sex_m")
K_SEED = 10            # RNG index for tuning draws (S1 folds 0-4, S3 9)
OUTP = PRED / "s4"
RES = ROOT / "results/s4"
CLIP = (40.0, 400.0)
LABELS = {"persist": "Persistence", "linear": "Linear extrapolation", "ridge_cgm": "Ridge (CGM only)",
          "xgb": "XGBoost", "catboost": "CatBoost", "lstm": "LSTM", "physio_pop": "Physiology only",
          "neural_ode": "Neural ODE (no physics)", "full": "Proposed (PINN-NODE-hypernet)",
          "ctxmod": "Context-modulated NODE (re-implemented)"}


def no_wearables(w: Windows) -> Windows:
    nan = np.full_like(w.hist_hr, np.nan)
    return Windows(w.meta, w.hist_g, nan, nan.copy(), w.tgt_g, w.tgt_mask)


def tab_features(w, cgm_only=False):
    X = tabular(w, use_activity=False, static_cols=STATIC, cgm_only=cgm_only)
    return X.drop(columns=[c for c in X.columns if c.startswith("hr_")])


def run_tab(kind, wtr, wte, cgm_only, n_threads):
    """run_tabular.run_learner with the S4 feature set (no HR)."""
    from run_tabular import SEED, fill_targets, fit_predict, masked_rmse, sample_configs
    rng = np.random.default_rng(SEED)
    sids = wtr.meta.sid.to_numpy()
    tr_s, va_s = inner_split(sorted(set(sids)), seed=SEED)
    itr, iva = np.isin(sids, tr_s), np.isin(sids, va_s)
    Xall = tab_features(wtr, cgm_only)
    g0 = wtr.hist_g[:, -1:]
    Yfill = fill_targets(np.nan_to_num(wtr.tgt_g - g0), wtr.tgt_mask)
    best = (np.inf, None)
    for cfg in sample_configs(kind, rng):
        st = Standardizer().fit(Xall[itr])
        P = fit_predict(kind, cfg, st.transform(Xall[itr]), Yfill[itr], st.transform(Xall[iva]), n_threads)
        r = masked_rmse(wtr.tgt_g[iva], np.clip(P + g0[iva], *CLIP), wtr.tgt_mask[iva])
        if r < best[0]:
            best = (r, cfg)
    st = Standardizer().fit(Xall)
    P = fit_predict(kind, best[1], st.transform(Xall), Yfill, st.transform(tab_features(wte, cgm_only)), n_threads)
    return np.clip(P + wte.hist_g[:, -1:], *CLIP), dict(val_rmse=round(best[0], 2), cfg=best[1])


def train(models, n_threads):
    w = no_wearables(load("cgmacros", sensor="libre"))
    ws = no_wearables(load("shanghai", sensor="libre"))
    OUTP.mkdir(parents=True, exist_ok=True)
    print(f"train windows {len(w)} ({w.meta.sid.nunique()} persons); test windows {len(ws)}", flush=True)
    for model in models:
        f = OUTP / f"{model}.npz"
        if f.exists():
            print(f"{model}: exists, skipped", flush=True)
            continue
        t0, c0 = time.time(), time.process_time()
        info = {}
        if model == "persist":
            P = np.repeat(ws.hist_g[:, -1:], 24, axis=1)
        elif model == "linear":
            from run_tabular import linear_extrap
            P = linear_extrap(ws)
        elif model in ("ridge_cgm", "xgb", "catboost"):
            kind = {"ridge_cgm": "ridge", "xgb": "xgb", "catboost": "cat"}[model]
            P, info = run_tab(kind, w, ws, model == "ridge_cgm", n_threads)
        elif model == "lstm":
            from run_neural import run
            P, sstd, cfg, vr, eps = run("lstm", w, ws, False, STATIC, K_SEED)
            info = dict(val_rmse=round(vr, 2), seed_std=round(float(sstd), 2), cfg=cfg, epochs=eps)
        elif model == "physio_pop":
            from run_physiology import fit_pop, predict, tensors
            pm, tr = fit_pop(tensors(w, "cgmacros"))
            P = predict(pm, tensors(ws, "shanghai"))
            info = dict(train_rmse=round(tr, 2))
        else:  # hybrid variants
            from run_hybrid import ens_params, ens_predict, fit_one
            ms, B, best, _ = fit_one(w, "cgmacros", model, STATIC, False, 6, K_SEED, 40, 6, seeds=(0, 1, 2),
                                     use_hr=False)
            Ts = B(ws, "shanghai")
            P = ens_predict(ms, Ts, cold=True)
            info = dict(val_rmse=round(best[0], 2), cfg=best[1])
            pp = pd.DataFrame(ens_params(ms, Ts))
            pp.insert(0, "sid", ws.meta.sid.values); pp.insert(1, "person", ws.meta.person.values)
            pp.to_csv(OUTP / f"{model}_params.csv", index=False)
        np.savez_compressed(f, pred=P, sid=ws.meta.sid.to_numpy().astype(str), meal_idx=ws.meta.meal_idx.to_numpy(),
                            extra=json.dumps(info, default=str))
        ok, p, y = horizon_errors(ws, P, 60)
        rm = float(np.sqrt(np.mean((p[ok] - y[ok]) ** 2)))
        log(f"S4-{model}", 7, "src/run_hybrid_search.py", dict(model=model, train="cgmacros_libre_all", static=STATIC, hr=False),
            "0,1,2" if model in ("lstm", "neural_ode", "full") else "0", time.time() - t0, time.process_time() - c0,
            dict(rmse60_all_windows=round(rm, 2), n_windows=int(ok.sum())), json.dumps(info, default=str)[:1500])
        print(f"{model}: done ({time.time() - t0:.0f}s)", flush=True)


# ----------------------------------------------------------------------------- evaluation
def horizon_errors(w, P, h):
    """Native-reading evaluation as the Libre sensitivity analysis: horizon h is measured from the anchor
    reading (t0 - libre_delta)."""
    d = np.nan_to_num(w.meta.libre_delta.to_numpy(float)).astype(int)
    j = (h - d) // 5 - 1
    r = np.arange(len(w))
    ok = w.tgt_mask[r, j] & ~np.isnan(P[r, j])
    return ok, P[r, j], w.tgt_g[r, j]


def populations(w):
    m = w.meta
    ins = m.person_insulin.astype(bool).to_numpy()
    comp = m.macro_complete.astype(bool).to_numpy()
    return {"S4": ~ins & comp, "S4-ins": ins & comp, "S4-all": np.ones(len(m), bool)}


def evaluate():
    ws = load("shanghai", sensor="libre")
    preds = {m: np.load(OUTP / f"{m}.npz")["pred"] for m in MODELS + DESCRIPTIVE if (OUTP / f"{m}.npz").exists()}
    person = ws.meta.person.to_numpy()
    rows, tests = [], []
    for pop, sel in populations(ws).items():
        for model, P in preds.items():
            for h in M.HORIZONS:
                ok, p, y = horizon_errors(ws, P, h)
                ok &= sel
                e = p[ok] - y[ok]
                Y1, P1, M1 = y[:, None].repeat(24, 1), p[:, None].repeat(24, 1), ok[:, None].repeat(24, 1)
                lo, hi = M.bootstrap_ci(Y1, np.nan_to_num(P1), M1, person, h=60)
                rows.append(dict(population=pop, model=model, label=LABELS[model], horizon=h, n_windows=int(ok.sum()),
                                 n_persons=len(set(person[ok])), rmse=float(np.sqrt(np.mean(e ** 2))), rmse_lo=lo,
                                 rmse_hi=hi, mae=float(np.mean(np.abs(e)))))
        if "full" not in preds:
            continue
        for h in (60, 30, 90, 120):
            pp, cols = {}, {}
            for model, P in preds.items():
                ok, p, y = horizon_errors(ws, P, h)
                ok &= sel
                if model in DESCRIPTIVE:
                    cols[model] = (ok, p, y)
                    continue
                pp[model] = pd.DataFrame({"person": person[ok], "e2": (p[ok] - y[ok]) ** 2}).groupby("person").e2.mean() ** 0.5
                cols[model] = (ok, p, y)
            T = M.wilcoxon_holm(pp, "full")
            lo_, hi_ = [], []
            for c in T.comparator:
                ok = cols["full"][0] & cols[c][0]
                y = cols["full"][2]
                rep = lambda a: a[:, None].repeat(24, 1)  # noqa: E731
                lo, hi = M.bootstrap_diff_ci(rep(y), rep(np.nan_to_num(cols["full"][1])), rep(np.nan_to_num(cols[c][1])),
                                             rep(ok), person, h=60)
                lo_.append(lo); hi_.append(hi)
            T["diff_lo"], T["diff_hi"] = lo_, hi_
            T.insert(0, "horizon", h); T.insert(0, "population", pop)
            tests.append(T)
            for c in [d for d in DESCRIPTIVE if d in cols]:      # unadjusted, descriptive (additional analysis 11)
                from scipy.stats import wilcoxon
                ok = cols["full"][0] & cols[c][0]
                y = cols["full"][2]
                a = pd.DataFrame({"person": person[ok], "e2": (cols["full"][1][ok] - y[ok]) ** 2}).groupby("person").e2.mean() ** 0.5
                b = pd.DataFrame({"person": person[ok], "e2": (cols[c][1][ok] - y[ok]) ** 2}).groupby("person").e2.mean() ** 0.5
                rep = lambda q: q[:, None].repeat(24, 1)  # noqa: E731
                lo, hi = M.bootstrap_diff_ci(rep(y), rep(np.nan_to_num(cols["full"][1])), rep(np.nan_to_num(cols[c][1])),
                                             rep(ok), person, h=60)
                tests.append(pd.DataFrame([dict(population=pop, horizon=h, comparator=c + " (descriptive, unadjusted)",
                                                n_persons=len(a), median_diff=float((a - b).median()),
                                                ref_better_in=int((a < b).sum()), p=float(wilcoxon(a, b)[1]), p_holm=np.nan,
                                                diff_lo=lo, diff_hi=hi)]))
    RES.mkdir(parents=True, exist_ok=True)
    R = pd.DataFrame(rows)
    R.to_csv(RES / "s4_results.csv", index=False)
    if tests:
        pd.concat(tests).to_csv(RES / "s4_tests.csv", index=False)
    print(R[R.horizon == 60].pivot(index="label", columns="population", values="rmse").round(2).to_string())
    if tests:
        TT = pd.concat(tests)
        print(TT[TT.horizon == 60][["population", "comparator", "n_persons", "median_diff", "ref_better_in", "p_holm",
                                     "diff_lo", "diff_hi"]].round(4).to_string(index=False))
    h4(ws)


def h4(ws):
    """S4-H4: per-person medians of the proposed model's cold-start parameters (primary population) vs HbA1c,
    fasting plasma glucose, fasting insulin, fasting C-peptide; Spearman, Holm over 6 x 4 tests."""
    from scipy.stats import spearmanr
    f = OUTP / "full_params.csv"
    if not f.exists():
        return
    pr = pd.read_csv(f, dtype={"sid": str, "person": str})
    sel = populations(ws)["S4"]
    keep = set(ws.meta.loc[sel, "sid"].astype(str) + "|" + ws.meta.loc[sel, "meal_idx"].astype(str))
    pr["key"] = ws.meta.sid.astype(str).values + "|" + ws.meta.meal_idx.astype(str).values
    pr = pr[pr.key.isin(keep)]
    # Plan addendum (the analysis plan): the six person-specific parameters x 4 clinical variables = 24 tests.
    # Correction 24.11.2026 (internal audit): the first version used every column of full_params.csv, including the
    # five global parameters (constant across persons, p = NaN), so Holm used m = 44 instead of 24.
    params = [c for c in ("Gb", "p1", "p2", "sigma", "kabs", "f_ra") if c in pr.columns]
    med = pr.groupby("person")[params].median()
    clin = ws.meta.groupby("person")[["hba1c", "fpg", "fasting_insulin", "fasting_cpeptide"]].first()
    D = med.join(clin, how="inner")
    rows = []
    for p in params:
        for c in clin.columns:
            j = D[[p, c]].dropna()
            rho, pv = spearmanr(j[p], j[c])
            rows.append(dict(param=p, clinical=c, n=len(j), rho=float(rho), p=float(pv)))
    T = pd.DataFrame(rows).dropna(subset=["p"]).sort_values("p").reset_index(drop=True)
    m, run, adj = len(T), 0.0, []
    assert m == 24, f"S4-H4 Holm family must have 24 tests, got {m}"
    for k, pv in enumerate(T.p):
        run = max(run, min(1.0, (m - k) * pv)); adj.append(run)
    T["p_holm"] = adj
    T.to_csv(RES / "s4_h4_spearman.csv", index=False)
    D.to_csv(RES / "s4_h4_person_params.csv")
    print(T.round(4).head(8).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--models", nargs="*", default=MODELS)
    a = ap.parse_args()
    if a.train:
        train(a.models, set_threads())
    if a.eval:
        evaluate()


if __name__ == "__main__":
    main()
