"""Numeric checks and a body-weight matched sensitivity for the follow-up."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from cv_models import ARMS, LEARNERS, collect, contrast, fold_splits, put, write_json


def rebuild_cohort(a, prepared, ds, original):
    (_, _, _, _, _, (_, _, keep, _, _)) = prepared
    w = ds.load("shanghai", sensor="libre").subset(np.flatnonzero(keep))
    m = w.meta.copy()
    valid, _, _ = original.horizon_errors(w, np.zeros_like(w.tgt_g), 60)
    m["valid"] = valid
    off = np.where(w.tgt_mask.any(1), 24 - np.argmax(w.tgt_mask[:, ::-1], 1), 0) * 5
    m["last_actual_target"] = m.t0 + pd.to_timedelta(off, unit="min")
    first = m[m.day < 1].groupby("sid").agg(
        context_n=("sid", "size"), last_origin=("t0", "max"), context_end=("last_actual_target", "max"))
    evaluation = m[m.day.ge(1) & m.valid].join(first, on="sid")
    summaries = []
    for ins, g in evaluation.groupby("person_insulin"):
        use = g.context_n.ge(2)
        summaries.append(dict(insulin=bool(ins), scored=len(g), with_context=int(use.sum()),
            overlap_actual=int((use & g.t0.lt(g.context_end)).sum()),
            overlap_120=int((use & g.t0.lt(g.last_origin + pd.Timedelta(minutes=120))).sum())))
    assert [(r["scored"], r["with_context"], r["overlap_actual"]) for r in summaries] == [
        (1177, 769, 0), (1387, 1063, 0)]
    old = pd.read_csv(a.repo / "results/treatment/m2_tests.csv")
    h5 = old[(old.family == "H5") & (old.population == "insulin") & (old.horizon == 60)].iloc[0]
    reference = {k: float(h5[k]) for k in ("pooled_diff", "diff_lo", "diff_hi", "p")}
    write_json(a.out / "legacy_verification.json", {"S2_context": summaries, "archived_H5": reference})
    print(summaries)


def verify_ridge(a, prepared, original):
    from dataset import Standardizer
    from sklearn.linear_model import Ridge
    w, engine = prepared[:2]
    y = w.meta.target60.to_numpy(float)
    has = w.meta.has60.to_numpy(bool)
    g0 = w.hist_g[:, -1]
    base = original.tab_features(w).assign(duration=w.meta.duration)
    max_change = 0.
    for k in range(5):
        confs = json.loads((a.scratch / f"tab_config{k}.json").read_text())
        with np.load(a.scratch / f"tab_fold{k}.npz") as saved:
            for c in confs:
                if c["learner"] != "ridge":
                    continue
                tr, te, _, _ = [arr[has[arr]] for arr in fold_splits(w, k, original, c["scope"])]
                details = engine.scenario_frames[c["timing"]]
                cols = [] if c["arm"] == "base" else original.INS_COLS
                if c["arm"] == "pk":
                    cols = cols + list(original.PK_IDX) + ["pk_mean120"]
                X = pd.concat([base, details[cols]], axis=1)
                s = Standardizer().fit(X.iloc[tr])
                xr, xt = [s.transform(X.iloc[v]).astype(np.float64) for v in (tr, te)]
                model = Ridge(alpha=c["config"]["alpha"], solver="svd").fit(xr, y[tr]-g0[tr])
                err = np.clip(model.predict(xt)+g0[te], *original.CLIP)-y[te]
                ref = saved[f'{c["scope"]}__ridge__{c["timing"]}__{c["arm"]}'][te]
                max_change = max(max_change, abs(np.sqrt(np.mean(err**2))-np.sqrt(ref.mean())))
    write_json(a.out / "ridge_numeric_check.json", dict(max_absolute_fold_arm_rmse_shift=max_change,
               description="Same selected alpha and normalizer, double-precision SVD instead of original solver"))
    print("maximum numerical shift", max_change)


def weight_matched(a, prepared, original):
    from dataset import Standardizer
    from run_tabular import sample_configs, make
    w, engine, strict = prepared[:3]
    y = w.meta.target60.to_numpy(float)
    has = w.meta.has60.to_numpy(bool)
    g0 = w.hist_g[:, -1]
    X0 = original.tab_features(w).assign(duration=w.meta.duration, weight_kg=engine.weight)
    k = a.fold
    tr, te, ti, va = [arr[has[arr]] for arr in fold_splits(w, k, original, "broad")]
    errors = {}
    for kind in LEARNERS:
        candidates = sample_configs(kind, np.random.default_rng(3000+k))[:(20 if kind == "ridge" else 10)]
        for arm in ARMS:
            col = [] if arm == "base" else original.INS_COLS
            if arm == "pk":
                col = col + list(original.PK_IDX) + ["pk_mean120"]
            X = pd.concat([X0, strict[col]], axis=1)
            s = Standardizer().fit(X.iloc[ti])
            def choose(cfg, s, i, v):
                estimator = make(kind, cfg, a.threads)
                if kind == "ridge":
                    estimator.set_params(solver="svd")
                typ = np.float64 if kind == "ridge" else np.float32
                estimator.fit(s.transform(X.iloc[i]).astype(typ), y[i]-g0[i])
                p = estimator.predict(s.transform(X.iloc[v]).astype(typ))
                return (np.clip(p + g0[v], *original.CLIP)-y[v])**2
            selected = min(candidates, key=lambda cfg: choose(cfg, s, ti, va).mean())
            errors[f"{kind}_{arm}"] = put(len(w), te, choose(selected, Standardizer().fit(X.iloc[tr]), tr, te))
    np.savez_compressed(a.scratch / f"weight_fold{k}.npz", **errors)


def weight_aggregate(a, prepared):
    m = prepared[0].meta
    e = collect(a, "weight")
    result = [contrast(m, m.broad, e[f"{l}_{arm}"], e[f"{l}_{ref}"],
                       "weight_matched", l, f"{arm}-{ref}", "broad")
              for l in LEARNERS for arm, ref in (("raw", "base"), ("pk", "raw"))]
    pd.DataFrame(result).to_csv(a.out / "weight_matched_effects.csv", index=False)

