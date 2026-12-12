"""Phase 3 tabular baselines: persistence, linear extrapolation, Ridge (CGM only), XGBoost, CatBoost.

Scenarios: S1 (5 person-level folds, CGMacros) and S3 (train all CGMacros -> test BIG IDEAs, shared features).
Targets: 24-point delta curve (glucose(t0+5..t0+120) - g0). Masked targets are excluded from fitting/evaluation.
Tuning: <= 20 configurations per model on a person-level inner validation split of the training persons.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import Standardizer, inner_split, load, scenario_s1, tabular  # noqa: E402
from experiment_log import log, save_preds, set_threads  # noqa: E402

N_CONFIGS = 20
SEED = 0
CLIP = (40.0, 400.0)


def masked_rmse(Y, P, M):
    return float(np.sqrt(np.mean(((P - Y) ** 2)[M])))


# ----------------------------------------------------------------------------- models
def persistence(w):
    return np.repeat(w.hist_g[:, -1:], 24, axis=1)


def linear_extrap(w):
    slope = (w.hist_g[:, -1] - w.hist_g[:, -7]) / 30.0
    tt = np.arange(1, 25) * 5.0
    return np.clip(w.hist_g[:, -1:] + slope[:, None] * tt[None], *CLIP)


def fill_targets(Yd, M):
    """Tree/linear learners need dense targets: masked entries are filled by per-row linear interpolation
    over observed future points (training rows only; never used for evaluation)."""
    Y = Yd.copy()
    tt = np.arange(Y.shape[1])
    for i in range(len(Y)):
        m = M[i]
        if m.all():
            continue
        Y[i, ~m] = np.interp(tt[~m], tt[m], Y[i, m])
    return Y


def sample_configs(kind, rng):
    cfgs = []
    for _ in range(N_CONFIGS):
        if kind == "ridge":
            cfgs.append(dict(alpha=float(10 ** rng.uniform(-3, 3))))
        elif kind == "xgb":
            cfgs.append(dict(max_depth=int(rng.choice([2, 3, 4, 5, 6])), n_estimators=int(rng.choice([100, 200, 400, 700])),
                             learning_rate=float(10 ** rng.uniform(-2, -0.7)), subsample=float(rng.uniform(0.6, 1.0)),
                             colsample_bytree=float(rng.uniform(0.5, 1.0)), min_child_weight=float(10 ** rng.uniform(0, 1.3)),
                             reg_lambda=float(10 ** rng.uniform(-1, 1.5))))
        elif kind == "cat":
            cfgs.append(dict(depth=int(rng.choice([3, 4, 5, 6, 8])), iterations=int(rng.choice([200, 400, 800])),
                             learning_rate=float(10 ** rng.uniform(-2, -0.7)), l2_leaf_reg=float(10 ** rng.uniform(0, 1.5))))
    return cfgs


def make(kind, cfg, n_threads):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=cfg["alpha"])
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", n_jobs=n_threads, random_state=SEED, **cfg)
    if kind == "cat":
        from catboost import CatBoostRegressor
        return CatBoostRegressor(loss_function="MultiRMSE", thread_count=n_threads, random_seed=SEED,
                                 verbose=False, allow_writing_files=False, **cfg)


def fit_predict(kind, cfg, Xtr, Ytr, Xte, n_threads):
    m = make(kind, cfg, n_threads)
    m.fit(Xtr, Ytr)
    return np.asarray(m.predict(Xte)).reshape(len(Xte), -1)


def run_learner(kind, wtr, wte, feat_kw, n_threads, rng):
    """Tune on inner split of training persons, refit on all training persons, predict test."""
    sids = wtr.meta.sid.to_numpy()
    tr_s, va_s = inner_split(sorted(set(sids)), seed=SEED)
    itr, iva = np.isin(sids, tr_s), np.isin(sids, va_s)
    Xall = tabular(wtr, **feat_kw)
    g0 = wtr.hist_g[:, -1:]
    Yd = wtr.tgt_g - g0
    Yfill = fill_targets(np.nan_to_num(Yd), wtr.tgt_mask)
    best = (np.inf, None)
    for cfg in sample_configs(kind, rng):
        st = Standardizer().fit(Xall[itr])
        P = fit_predict(kind, cfg, st.transform(Xall[itr]), Yfill[itr], st.transform(Xall[iva]), n_threads)
        r = masked_rmse(wtr.tgt_g[iva], np.clip(P + g0[iva], *CLIP), wtr.tgt_mask[iva])
        if r < best[0]:
            best = (r, cfg)
    st = Standardizer().fit(Xall)
    Xte = tabular(wte, **feat_kw)
    P = fit_predict(kind, best[1], st.transform(Xall), Yfill, st.transform(Xte), n_threads)
    return np.clip(P + wte.hist_g[:, -1:], *CLIP), best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["persist", "linear", "ridge_cgm", "xgb", "catboost"])
    ap.add_argument("--scenarios", nargs="*", default=["S1", "S3"])
    args = ap.parse_args()
    n_threads = set_threads()
    w = load("cgmacros")
    wb = load("bigideas") if "S3" in args.scenarios else None
    kinds = {"ridge_cgm": ("ridge", dict(cgm_only=True)), "xgb": ("xgb", {}), "catboost": ("cat", {})}
    s3_kw = dict(use_activity=False, static_cols=("sex_m",))
    for model in args.models:
        for sc in args.scenarios:
            t0, c0 = time.time(), time.process_time()
            rng = np.random.default_rng(SEED)
            notes = ""
            if sc == "S1":
                P = np.full_like(w.tgt_g, np.nan)
                best_cfgs = []
                for k in range(5):
                    itr, ite = scenario_s1(w, k)
                    wtr, wte = w.subset(itr), w.subset(ite)
                    if model == "persist":
                        P[ite] = persistence(wte)
                    elif model == "linear":
                        P[ite] = linear_extrap(wte)
                    else:
                        kind, kw = kinds[model]
                        P[ite], best = run_learner(kind, wtr, wte, kw, n_threads, np.random.default_rng(SEED + k))
                        best_cfgs.append(best)
                Y, M = w.tgt_g, w.tgt_mask
                notes = f"best inner-val per fold: {[(round(b[0], 2), b[1]) for b in best_cfgs]}" if best_cfgs else ""
            else:  # S3
                if model == "persist":
                    P = persistence(wb)
                elif model == "linear":
                    P = linear_extrap(wb)
                else:
                    kind, kw = kinds[model]
                    P, best = run_learner(kind, w, wb, {**kw, **s3_kw} if model != "ridge_cgm" else kw, n_threads, rng)
                    notes = f"best inner-val {round(best[0], 2)} {best[1]}"
                Y, M = wb.tgt_g, wb.tgt_mask
            save_preds(model, sc, P)
            i60 = 60 // 5 - 1
            rm60 = float(np.sqrt(np.mean(((P[:, i60] - Y[:, i60]) ** 2)[M[:, i60]])))
            log(f"F3-{model}-{sc}", 3, "src/baselines/run_tabular.py", dict(model=model, scenario=sc, n_configs=N_CONFIGS),
                SEED, time.time() - t0, time.process_time() - c0, dict(rmse60=round(rm60, 2)), notes[:1500])
            print(f"{model:10s} {sc}: RMSE60={rm60:.2f}  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
