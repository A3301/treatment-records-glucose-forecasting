"""Model training for the treatment-record forecasting study.

Cohort: records stamped at or before t0, no selection on future events (strict_cohort.py).

Tasks
  prepare                         cohort, strict (t0) treatment features, PK curve, action curve
  prepare-pk                      exogenous insulin with t_max x0.67 and x1.5 (strict cutoff)
  hybrid --arm A0..A4|pk067|pk150 --fold k
  tabular --learner ridge|xgb|cat --arm base|raw|pk|act --fold k
Outputs go to <run>/preds; aggregate-level results are produced by aggregate_results.py.
"""
import argparse
import copy
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strict_cohort as F  # noqa: E402

HYB = {  # treatment summaries, AGI factor, I_ext to correction, s_ext*I_ext in dX/dt
    "A0": (False, False, False, False),
    "A1": (True, False, False, False),
    "A2": (True, True, False, False),
    "A3": (True, True, True, False),
    "A4": (True, True, True, True),
    "pk067": (True, True, True, True),
    "pk150": (True, True, True, True),
}
SEEDS = (0, 1, 2)
N_CFG = {"ridge": 20, "xgb": 20, "cat": 10}
ACT_P2 = 0.025          # population p2 of the model (physiology.DEFAULTS), 1/min
DT_GRID = 1.25
IDX = (144, 168, 192, 216, 240)
ACT_COLS = ["act_t0", "act_30", "act_60", "act_90", "act_120", "act_mean120"]


def ns(**kw):
    return argparse.Namespace(**kw)


def action_curve(exo, p2=ACT_P2, dt=DT_GRID):
    """Exogenous plasma insulin passed through the remote compartment dX/dt = -p2 (X - I)."""
    a = np.exp(-p2 * dt)
    X = np.empty_like(exo, dtype=np.float64)
    X[:, 0] = exo[:, 0]
    for j in range(1, exo.shape[1]):
        X[:, j] = a * X[:, j - 1] + (1 - a) * 0.5 * (exo[:, j - 1] + exo[:, j])
    out = pd.DataFrame({c: X[:, i] for c, i in zip(ACT_COLS[:5], IDX)})
    out["act_mean120"] = X[:, 144:].mean(1)
    return out


def paths(a):
    run = a.run
    return run / "data/processed", run / "preds"


def load_prepared(a):
    scratch, _ = paths(a)
    ds, prep, original, merge = F.setup(a.repo, scratch)
    return joblib.load(scratch / "prepared.joblib"), original


def task_prepare(a):
    scratch, preds = paths(a)
    scratch.mkdir(parents=True, exist_ok=True)
    preds.mkdir(parents=True, exist_ok=True)
    ds, prep, original, merge = F.setup(a.repo, scratch)
    fa = ns(repo=a.repo, processed=a.processed, archive=a.archive, scratch=scratch, out=a.run / "audit")
    w, data, strict, exo, agi, _legacy = F.prepare(fa, ds, prep, original, merge)
    act = action_curve(exo)
    m = w.meta
    m["meal_dose_visible"] = strict.meal_dose_iu.to_numpy() > 0
    joblib.dump(dict(w=w, data=data, strict=strict, exo=exo, agi=agi, act=act), scratch / "prepared.joblib")
    sel = m.broad & m.has60 & m.person_insulin
    print(json.dumps(dict(windows=len(m), broad_scored=int((m.broad & m.has60).sum()),
                          insulin_scored=int(sel.sum()), insulin_persons=int(m.loc[sel, "person"].nunique()),
                          meal_dose_visible=int((sel & m.meal_dose_visible).sum()))), flush=True)


def task_prepare_pk(a):
    P, _ = load_prepared(a)
    import insulin_pk as pk
    scratch, _ = paths(a)
    data = P["data"]
    for scale in (0.67, 1.5):
        eng = copy.copy(data)
        spec = copy.deepcopy(data.spec)
        for c in pk.COMPONENTS:
            spec[f"tmax_{c}"] *= scale
        eng.spec, eng.taus = spec, pk.class_taus(spec)
        _, exo_s, _, _ = eng.build(0)
        np.save(scratch / f"exo_pk{int(round(scale * 100)):03d}.npy", exo_s)
        print("pk", scale, float(np.abs(exo_s - P["exo"]).max()), flush=True)


def task_hybrid(a):
    P, original = load_prepared(a)
    import torch
    from model_hybrid import predict, train_model
    from treatment_hybrid_model import HybridM2
    from run_hybrid import sample_configs

    class InsulinGate(HybridM2):
        def __init__(self, dims, cfg, active):
            super().__init__(*dims, cfg, variant="full")
            self.active = active

        def person_params(self, *args):
            ps, film = super().person_params(*args)
            if not self.active:
                ps["s_ext"] = torch.zeros_like(ps["s_ext"])
            return ps, film

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    scratch, preds = paths(a)
    out = preds / f"hyb_{a.arm}_f{a.fold}.npz"
    if out.exists():
        print("exists", out, flush=True)
        return
    w, strict, exo, agi = P["w"], P["strict"], P["exo"], P["agi"]
    if a.arm in ("pk067", "pk150"):
        exo = np.load(scratch / f"rev_exo_{a.arm}.npy").astype(np.float32)
    feat, use_agi, use_exo, active = HYB[a.arm]
    use = strict if feat else strict.assign(**dict.fromkeys(original.INS_COLS, 0.))
    ww = F_merge(w, use)
    X = exo.astype(np.float32) if use_exo else np.zeros_like(exo, dtype=np.float32)
    G = agi.astype(np.float32) if use_agi else np.zeros_like(agi, dtype=np.float32)
    k = a.fold
    from cv_models import fold_splits
    _, te, ti, va = fold_splits(w, k, original, "broad")
    B = original.BuilderM2(ww.subset(ti), "full")
    Ttr, Tva, Tte = (B(ww.subset(ix), X[ix], G[ix]) for ix in (ti, va, te))
    dims = tuple(Ttr[c].shape[1] for c in ("xs", "xc", "xw"))
    t_start = time.perf_counter()
    trials = []
    if a.arm.startswith("pk"):
        ref = json.loads(str(np.load(preds / f"hyb_A4_f{k}.npz")["info"]))
        cfgs = [ref["cfg"]]
    else:
        cfgs = sample_configs(6, np.random.default_rng(2000 + k))
    best = (np.inf, None, None)
    for cfg in cfgs:
        torch.manual_seed(0)
        model, vl, ep = train_model(InsulinGate(dims, cfg, active), Ttr, Tva, cfg, seed=0, max_epochs=40, patience=6)
        trials.append(dict(cfg=cfg, val_rmse=float(vl), epochs=int(ep)))
        print(f"{a.arm} f{k} cfg val={vl:.2f} ep={ep}", flush=True)
        if vl < best[0]:
            best = (vl, cfg, model)
    cfg = best[1]
    seed_preds, seed_val = [], []
    for s in SEEDS:
        if s == 0:
            model, vl = best[2], best[0]   # identical to retraining seed 0 with the selected configuration
        else:
            torch.manual_seed(s)
            model, vl, _ = train_model(InsulinGate(dims, cfg, active), Ttr, Tva, cfg, seed=s, max_epochs=40, patience=6)
        p = predict(model, Tte, cold=True)
        assert np.isfinite(p).all()
        seed_preds.append(p.astype(np.float32))
        seed_val.append(float(vl))
    info = dict(arm=a.arm, fold=k, cfg=cfg, trials=trials, seed_val=seed_val, n_train=len(ti), n_val=len(va),
                n_test=len(te), elapsed_s=time.perf_counter() - t_start, threads=a.threads)
    np.savez_compressed(out, te=te, pred=np.stack(seed_preds), info=json.dumps(info, default=str))
    print(json.dumps(dict(arm=a.arm, fold=k, val=seed_val, s=round(info["elapsed_s"])), default=str), flush=True)


TRAJ_IDX = (2, 5, 8, 11, 14, 17, 20, 23)      # +15, +30, ..., +120 min on the 5-min target grid
STACK = {"stack_A4": ("A4", True), "stack_A0": ("A0", False), "stack_A0raw": ("A0", True)}


def crossfit_groups(w, tr, k, n_parts=4):
    persons = np.array(sorted(set(w.meta.person.iloc[tr].astype(str))))
    rng = np.random.default_rng(4000 + k)
    rng.shuffle(persons)
    return [set(g) for g in np.array_split(persons, n_parts)]


def task_crossfit(a):
    """Out-of-fold hybrid trajectories for the outer-training persons (4-way cross-fit, selected configuration,
    seed 0) and test-person trajectories from the same four models. Test persons are never used for fitting."""
    P, original = load_prepared(a)
    import torch
    from model_hybrid import predict, train_model
    from treatment_hybrid_model import HybridM2
    from cv_models import fold_splits

    class InsulinGate(HybridM2):
        def __init__(self, dims, cfg, active):
            super().__init__(*dims, cfg, variant="full")
            self.active = active

        def person_params(self, *args):
            ps, film = super().person_params(*args)
            if not self.active:
                ps["s_ext"] = torch.zeros_like(ps["s_ext"])
            return ps, film

    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    scratch, preds = paths(a)
    stack_dir = a.run / "stack"
    stack_dir.mkdir(exist_ok=True)
    out = stack_dir / f"cf_{a.arm}_f{a.fold}_p{a.part}.npz"
    if out.exists():
        return
    w, strict, exo, agi = P["w"], P["strict"], P["exo"], P["agi"]
    feat, use_agi, use_exo, active = HYB[a.arm]
    ww = F_merge(w, strict if feat else strict.assign(**dict.fromkeys(original.INS_COLS, 0.)))
    X = exo.astype(np.float32) if use_exo else np.zeros_like(exo, dtype=np.float32)
    G = agi.astype(np.float32) if use_agi else np.zeros_like(agi, dtype=np.float32)
    k = a.fold
    tr, te, _, _ = fold_splits(w, k, original, "broad")
    group = crossfit_groups(w, tr, k)[a.part]
    in_group = w.meta.person.iloc[tr].astype(str).isin(group).to_numpy()
    hold, fit = tr[in_group], tr[~in_group]
    fi, fv = original.person_inner(w.subset(fit))
    fi, fv = fit[fi], fit[fv]
    cfg = json.loads(str(np.load(preds / f"hyb_{a.arm}_f{k}.npz")["info"]))["cfg"]
    B = original.BuilderM2(ww.subset(fi), "full")
    Ttr, Tva, Th, Tte = (B(ww.subset(ix), X[ix], G[ix]) for ix in (fi, fv, hold, te))
    dims = tuple(Ttr[c].shape[1] for c in ("xs", "xc", "xw"))
    t0 = time.perf_counter()
    torch.manual_seed(0)
    model, vl, ep = train_model(InsulinGate(dims, cfg, active), Ttr, Tva, cfg, seed=0, max_epochs=40, patience=6)
    ph, pt = predict(model, Th, cold=True), predict(model, Tte, cold=True)
    assert np.isfinite(ph).all() and np.isfinite(pt).all()
    np.savez_compressed(out, hold=hold, te=te, pred_hold=ph.astype(np.float32), pred_te=pt.astype(np.float32),
                        info=json.dumps(dict(arm=a.arm, fold=k, part=a.part, val=float(vl), epochs=int(ep),
                                             n_fit=len(fi), n_val=len(fv), n_hold=len(hold),
                                             elapsed_s=time.perf_counter() - t0, cfg=cfg), default=str))
    print(f"crossfit {a.arm} f{k} p{a.part} val={vl:.2f} ep={ep}", flush=True)


def hybrid_features(a, w, arm, k):
    stack_dir = a.run / "stack"
    H = np.full((len(w), 24), np.nan, np.float32)
    tests = []
    for j in range(4):
        z = np.load(stack_dir / f"cf_{arm}_f{k}_p{j}.npz")
        H[z["hold"]] = z["pred_hold"]
        tests.append(z["pred_te"])
        te = z["te"]
    H[te] = np.mean(tests, 0)
    g0 = w.hist_g[:, -1]
    return pd.DataFrame({f"hyb_d{5 * (i + 1)}": H[:, i] - g0 for i in TRAJ_IDX})


def F_merge(w, frame):
    from cv_models import merge_features
    return merge_features(w, frame)


def make_model(kind, cfg, seed, threads):
    if kind == "ridge":
        from sklearn.linear_model import Ridge
        return Ridge(alpha=cfg["alpha"])
    if kind == "xgb":
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method="hist", n_jobs=threads, random_state=seed, **cfg)
    from catboost import CatBoostRegressor
    return CatBoostRegressor(loss_function="MultiRMSE", thread_count=threads, random_seed=seed, verbose=False,
                             allow_writing_files=False, **cfg)


def tab_matrix(P, original, arm):
    w, strict = P["w"], P["strict"]
    X = original.tab_features(w).reset_index(drop=True)
    X["duration"] = w.meta.duration.to_numpy(float)
    if arm == "base":
        return X
    X = pd.concat([X, strict[list(original.INS_COLS)].reset_index(drop=True).astype(float)], axis=1)
    if arm == "pk":
        X = pd.concat([X, strict[list(original.PK_IDX) + ["pk_mean120"]].reset_index(drop=True)], axis=1)
    elif arm == "act":
        X = pd.concat([X, P["act"].reset_index(drop=True)], axis=1)
    return X


def task_tabular(a):
    P, original = load_prepared(a)
    from dataset import Standardizer
    from run_tabular import fill_targets, masked_rmse, sample_configs
    from cv_models import fold_splits
    _, preds = paths(a)
    out = preds / f"tab_{a.learner}_{a.arm}_f{a.fold}.npz"
    if out.exists():
        print("exists", out, flush=True)
        return
    w = P["w"]
    k = a.fold
    tr, te, ti, va = fold_splits(w, k, original, "broad")
    if a.arm in STACK:
        hyb, with_raw = STACK[a.arm]
        Hf = hybrid_features(a, w, hyb, k)
        assert np.isfinite(Hf.to_numpy()[np.r_[tr, te]]).all()
        X = pd.concat([tab_matrix(P, original, "raw" if with_raw else "base"), Hf], axis=1)
    else:
        X = tab_matrix(P, original, a.arm)
    g0 = w.hist_g[:, -1:]
    Yfill = fill_targets(np.nan_to_num(w.tgt_g - g0), w.tgt_mask)
    clip = original.CLIP
    t_start = time.perf_counter()
    cfgs = sample_configs(a.learner, np.random.default_rng(3000 + k))[:N_CFG[a.learner]]
    trials, best = [], (np.inf, None)
    st = Standardizer().fit(X.iloc[ti])
    xi, xv = st.transform(X.iloc[ti]), st.transform(X.iloc[va])
    for cfg in cfgs:
        m = make_model(a.learner, cfg, 0, a.threads).fit(xi, Yfill[ti])
        p = np.clip(np.asarray(m.predict(xv)).reshape(len(va), -1) + g0[va], *clip)
        r = masked_rmse(w.tgt_g[va], p, w.tgt_mask[va])
        trials.append(dict(cfg=cfg, val_rmse=r))
        if r < best[0]:
            best = (r, cfg)
    st = Standardizer().fit(X.iloc[tr])
    xtr, xte = st.transform(X.iloc[tr]), st.transform(X.iloc[te])
    seeds = (0,) if a.learner == "ridge" else SEEDS
    seed_preds = []
    for s in seeds:
        m = make_model(a.learner, best[1], s, a.threads).fit(xtr, Yfill[tr])
        seed_preds.append(np.clip(np.asarray(m.predict(xte)).reshape(len(te), -1) + g0[te], *clip).astype(np.float32))
    info = dict(learner=a.learner, arm=a.arm, fold=k, cfg=best[1], val_rmse=best[0], trials=trials,
                n_features=X.shape[1], features=list(X.columns), elapsed_s=time.perf_counter() - t_start)
    np.savez_compressed(out, te=te, pred=np.stack(seed_preds), info=json.dumps(info, default=str))
    print(json.dumps(dict(learner=a.learner, arm=a.arm, fold=k, val=round(best[0], 2),
                          s=round(info["elapsed_s"]))), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "processed", "archive", "run"):
        p.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve())
    p.add_argument("task", choices=["prepare", "prepare-pk", "hybrid", "tabular", "crossfit"])
    p.add_argument("--part", type=int, choices=range(4))
    p.add_argument("--arm")
    p.add_argument("--learner", choices=["ridge", "xgb", "cat"])
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--threads", type=int, default=1)
    a = p.parse_args()
    {"prepare": task_prepare, "prepare-pk": task_prepare_pk, "hybrid": task_hybrid, "tabular": task_tabular,
     "crossfit": task_crossfit}[a.task](a)


if __name__ == "__main__":
    main()
