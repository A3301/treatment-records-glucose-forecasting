"""Phase 4/5 runner for the hybrid model and its variants.

S1 : 5 outer person-level folds, cold start (static features only)                       -> {variant}__S1
S2 : same models, test persons' first N days as context (N=1,2,3), eval windows day >= 3  -> {variant}__S2_N{N}
S3 : train on all CGMacros (shared features: sex only, no activity) -> BIG IDEAs cold / N=3 -> {variant}__S3 / __S3p
Tuning: N_CONFIGS random configurations per outer fold on the person-level inner split (cold-start validation).
Final: best configuration, seeds 0,1,2, predictions averaged. Person parameters (cold) saved for H4.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import ROOT, inner_split, load, scenario_s1  # noqa: E402
from experiment_log import PRED, log, save_preds, set_threads  # noqa: E402
from model_hybrid import (HybridModel, Scaler, context_summary, person_parameters, person_static,  # noqa: E402
                          predict, train_model, window_ctx)
from physiology import meal_events  # noqa: E402

SEEDS = (0, 1, 2)


def sample_configs(n, rng):
    return [dict(hidden=int(rng.choice([16, 32, 64])), lr=float(rng.choice([3e-3, 6e-3, 1e-2])),
                 lam_ode=float(rng.choice([0.01, 0.1, 1.0])), lam_basal=float(rng.choice([0.1, 1.0])),
                 batch=int(rng.choice([64, 128])), hyper_scale=float(rng.choice([0.5, 1.0])),
                 wd=float(rng.choice([0.0, 1e-4])), kappa=0.2, cmax=3.0) for _ in range(n)]


class Builder:
    """Builds tensors; all scalers fitted on the given training windows only."""

    def __init__(self, wtr, static_cols, use_activity, use_hr=None):
        self.static_cols, self.use_activity, self.use_hr = static_cols, use_activity, use_hr
        self.ss = Scaler().fit(person_static(wtr, static_cols))
        self.sc = Scaler().fit(context_summary(wtr, 3))
        self.sw = Scaler().fit(window_ctx(wtr, use_activity, use_hr))

    def __call__(self, w, ds, n_days=3):
        ev, evm = meal_events(w.meta, ds, ROOT)
        cs = context_summary(w, n_days)
        cold = cs.copy(); cold.loc[:, :] = np.nan; cold["c_avail"] = 0.0
        return dict(xs=self.ss(person_static(w, self.static_cols)), xc=self.sc(cs), xc_cold=self.sc(cold),
                    xw=self.sw(window_ctx(w, self.use_activity, self.use_hr)), hg=torch.tensor(w.hist_g),
                    hm=torch.tensor(~np.isnan(w.hist_g)), ev=torch.tensor(ev), evm=torch.tensor(evm),
                    y=torch.tensor(np.nan_to_num(w.tgt_g)), m=torch.tensor(w.tgt_mask).float())


def fit_one(wtr, ds, variant, static_cols, use_activity, n_configs, k, max_epochs, patience,
            fixed_cfg=None, seeds=SEEDS, use_hr=None):
    sids = wtr.meta.sid.to_numpy()
    tr_s, va_s = inner_split(sorted(set(sids)), seed=0)
    wi = wtr.subset(np.flatnonzero(np.isin(sids, tr_s)))
    wv = wtr.subset(np.flatnonzero(np.isin(sids, va_s)))
    B = Builder(wi, static_cols, use_activity, use_hr)
    Ti, Tv = B(wi, ds), B(wv, ds)
    dims = (Ti["xs"].shape[1], Ti["xc"].shape[1], Ti["xw"].shape[1])
    p_drop = 0.5 if variant != "ctxmod" else 0.0
    best = (np.inf, fixed_cfg)
    cfgs = [] if fixed_cfg is not None else sample_configs(n_configs, np.random.default_rng(1000 + k))
    for cfg in cfgs:
        m, vl, ep = train_model(HybridModel(*dims, cfg, variant), Ti, Tv, cfg, seed=0,
                                max_epochs=max_epochs, patience=patience, p_drop=p_drop)
        print(f"   cfg val_rmse={vl:.2f} ep={ep} {cfg}", flush=True)
        if vl < best[0]:
            best = (vl, cfg)
    models, vls = [], []
    for s in seeds:
        m, vl, ep = train_model(HybridModel(*dims, best[1], variant), Ti, Tv, best[1], seed=s,
                                max_epochs=max_epochs, patience=patience, p_drop=p_drop)
        models.append(m); vls.append(vl)
    if fixed_cfg is not None:
        best = (float(np.mean(vls)), fixed_cfg)
    # inner-validation (cold-start) ensemble residuals for split-conformal intervals (plan: S1 uncertainty)
    pv = ens_predict(models, Tv, cold=True)
    res = np.where(wv.tgt_mask, np.abs(pv - wv.tgt_g), np.nan)
    return models, B, best, res


def conformal_q(res, alpha):
    """Per-horizon split-conformal quantile of absolute residuals: ceil((n+1)(1-alpha))/n empirical quantile."""
    q = np.full(res.shape[1], np.nan)
    for j in range(res.shape[1]):
        r = np.sort(res[~np.isnan(res[:, j]), j])
        n = len(r)
        if n:
            q[j] = r[min(n - 1, int(np.ceil((n + 1) * (1 - alpha))) - 1)]
    return q


def finetune_person(models, T, ctx_rows, ev_rows, steps=30, lr=1e-3):
    """H2 comparator 'ince ayar': copy each seed model and fine-tune all weights on the person's context-day
    windows (cold-start input), then predict that person's evaluation windows."""
    import copy
    from model_hybrid import loss_fn, to_batch
    preds = []
    bc = to_batch(T, torch.as_tensor(ctx_rows)); bc["xc"] = bc["xc_cold"]
    be = to_batch(T, torch.as_tensor(ev_rows))
    for m0 in models:
        m = copy.deepcopy(m0); m.train()
        opt = torch.optim.Adam(m.parameters(), lr=lr)
        for _ in range(steps):
            opt.zero_grad()
            fut, aux = m(bc)
            loss, _ = loss_fn(fut, aux, bc, m.cfg, m.variant)
            loss.backward(); opt.step()
        preds.append(predict(m, be, cold=True))
    return np.mean(preds, 0)


def ens_predict(models, T, cold):
    return np.mean([predict(m, T, cold=cold) for m in models], 0)


def ens_params(models, T):
    ps = [person_parameters(m, T, cold=True) for m in models]
    return {k: np.mean([p[k] for p in ps], 0) for k in ps[0]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="full")
    ap.add_argument("--scenarios", nargs="*", default=["S1", "S3"])
    ap.add_argument("--configs", type=int, default=6)
    ap.add_argument("--max-epochs", type=int, default=40)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--folds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--cfg-from", default=None, help="reuse per-fold best configs of another variant (ablations)")
    ap.add_argument("--n-seeds", type=int, default=3)
    ap.add_argument("--tag", default="", help="save S1 predictions as <variant>_<tag> (S1 only; no S2, fine-tuning "
                                              "or conformal outputs). Used for the seed-matched full model (additional analysis 14)")
    args = ap.parse_args()
    seeds = tuple(range(args.n_seeds))
    name = f"{args.variant}_{args.tag}" if args.tag else args.variant
    fixed = {}
    if args.cfg_from:
        ex = json.loads(str(np.load(PRED / f"{args.cfg_from}__S1.npz")["extra"]))
        fixed = {d["fold"]: d["cfg"] for d in ex["info"]}
        ex3 = PRED / f"{args.cfg_from}__S3.npz"
        if ex3.exists():
            fixed[9] = json.loads(str(np.load(ex3)["extra"]))["cfg"]
    set_threads()
    v = args.variant
    static = ("Age", "BMI", "sex_m")
    if v == "no_static":
        static = ()
    if v == "hba1c":
        static = ("Age", "BMI", "sex_m", "hba1c")
    use_act = v != "no_activity"
    w = load("cgmacros")
    t0, c0 = time.time(), time.process_time()
    if "S1" in args.scenarios:
        P1 = np.full_like(w.tgt_g, np.nan)
        P2 = {n: np.full_like(w.tgt_g, np.nan) for n in (1, 2, 3)}
        Pft = np.full_like(w.tgt_g, np.nan)
        Q = {a_: np.full_like(w.tgt_g, np.nan) for a_ in (0.2, 0.05)}   # conformal half-widths per window
        do_ft = v in ("full", "neural_ode", "ctxmod") and not args.tag
        params, info = [], []
        for k in args.folds:
            itr, ite = scenario_s1(w, k)
            wtr, wte = w.subset(itr), w.subset(ite)
            models, B, best, res = fit_one(wtr, "cgmacros", v, static, use_act, args.configs, k, args.max_epochs,
                                           args.patience, fixed_cfg=fixed.get(k), seeds=seeds)
            Tte = B(wte, "cgmacros")
            P1[ite] = ens_predict(models, Tte, cold=True)
            for a_ in (0.2, 0.05):
                Q[a_][ite] = conformal_q(res, a_)[None, :]
            ev_rows = wte.meta.day.to_numpy() >= 3
            for n in (1, 2, 3):
                Tn = B(wte, "cgmacros", n_days=n)
                P2[n][ite[ev_rows]] = ens_predict(models, Tn, cold=False)[ev_rows]
            if do_ft:
                day, sid_te = wte.meta.day.to_numpy(), wte.meta.sid.to_numpy()
                for s in np.unique(sid_te):
                    ctx_r = np.flatnonzero((sid_te == s) & (day < 3)); ev_r = np.flatnonzero((sid_te == s) & (day >= 3))
                    if len(ctx_r) >= 2 and len(ev_r):
                        Pft[ite[ev_r]] = finetune_person(models, Tte, ctx_r, ev_r)
            pp = ens_params(models, Tte)
            pdf = pd.DataFrame({kk: vv for kk, vv in pp.items()}); pdf.insert(0, "sid", wte.meta.sid.values)
            params.append(pdf)
            info.append(dict(fold=k, val_rmse=round(best[0], 2), cfg=best[1]))
            print(f"fold {k} done: val {best[0]:.2f} ({time.time() - t0:.0f}s)", flush=True)
        if len(args.folds) == 5 and args.tag:
            save_preds(name, "S1", P1, dict(info=info, seeds=list(seeds)))
            pd.concat(params).to_csv(PRED / f"{name}__S1_params.csv", index=False)
        elif len(args.folds) == 5:
            save_preds(v, "S1", P1, dict(info=info))
            np.savez_compressed(PRED / f"{v}__S1_conformal.npz", q80=Q[0.2], q95=Q[0.05])
            for n in (1, 2, 3):
                save_preds(v, f"S2_N{n}", P2[n])
            if do_ft:
                save_preds(v, "S2_ft", Pft)
            pd.concat(params).to_csv(PRED / f"{v}__S1_params.csv", index=False)
        i = 11
        ok = w.tgt_mask[:, i] & ~np.isnan(P1[:, i])
        rm = float(np.sqrt(np.mean((P1[ok, i] - w.tgt_g[ok, i]) ** 2)))
        log(f"F4-{name}-S1", 4, "src/run_hybrid.py", dict(variant=v, tag=args.tag, configs=args.configs,
            max_epochs=args.max_epochs, folds=args.folds, cfg_from=args.cfg_from), ",".join(map(str, seeds)),
            time.time() - t0, time.process_time() - c0, dict(rmse60=round(rm, 2)), str(info)[:1500])
        print(f"{name} S1 RMSE60 = {rm:.2f}", flush=True)
    if "S3" in args.scenarios:
        t1 = time.time()
        wb = load("bigideas")
        models, B, best, _ = fit_one(w, "cgmacros", v, ("sex_m",) if v not in ("no_static",) else (), False,
                                  args.configs, 9, args.max_epochs, args.patience, fixed_cfg=fixed.get(9), seeds=seeds,
                                  use_hr=v != "no_activity")   # S3 shared set keeps HR, drops activity
        Tb = B(wb, "bigideas")
        P3 = ens_predict(models, Tb, cold=True)
        P3p = np.full_like(wb.tgt_g, np.nan)
        ev_rows = wb.meta.day.to_numpy() >= 3
        P3p[ev_rows] = ens_predict(models, Tb, cold=False)[ev_rows]
        save_preds(v, "S3", P3, dict(cfg=best[1])); save_preds(v, "S3p", P3p)
        i = 11
        rm = float(np.sqrt(np.mean(((P3[:, i] - wb.tgt_g[:, i]) ** 2)[wb.tgt_mask[:, i]])))
        log(f"F4-{v}-S3", 4, "src/run_hybrid.py", dict(variant=v, configs=args.configs), "0,1,2",
            time.time() - t1, 0, dict(rmse60=round(rm, 2)), json.dumps(best[1]))
        print(f"{v} S3 RMSE60 = {rm:.2f}", flush=True)


if __name__ == "__main__":
    main()
