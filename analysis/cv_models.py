"""Cross-validation folds, feature merging and patient-block inference."""
import json
import io
import time
import zipfile
from functools import partial

import joblib
import numpy as np
import pandas as pd

BOOT, SEED = 5000, 2626
TIMING = ("minus15", "plus15")
STRESS = ("drop10", "drop30", "jitter15")
LEARNERS = ("ridge", "xgb")
ARMS = ("base", "raw", "pk")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def merge_features(w, frame):
    return type(w)(w.meta.assign(**{c: frame[c].to_numpy() for c in frame}), w.hist_g,
                   w.hist_hr, w.hist_act, w.tgt_g, w.tgt_mask)


def fold_splits(w, k, original, scope):
    train_scope = w.meta[scope].to_numpy(bool)
    tr = np.flatnonzero(train_scope & w.meta.fold.ne(k))
    te = np.flatnonzero(train_scope & w.meta.fold.eq(k))
    ii, iv = original.person_inner(w.subset(tr))
    train_person, inner_a, inner_b, test_person = [set(w.meta.person.iloc[v]) for v in (tr, tr[ii], tr[iv], te)]
    assert inner_a.isdisjoint(inner_b) and train_person.isdisjoint(test_person)
    return tr, te, tr[ii], tr[iv]


def predict_tab(model, scaler, X, baseline, clip):
    return np.clip(model.predict(scaler.transform(X)) + baseline, *clip)


def tabular(a, prepared, original):
    from dataset import Standardizer
    from run_tabular import sample_configs, make
    w, data, strict, _, _, _ = prepared
    m = w.meta
    base = original.tab_features(w).reset_index(drop=True)
    base["duration"] = m.duration.to_numpy(float)
    baseline = w.hist_g[:, -1]
    base_error, picked = {}, []
    raw_cols = original.INS_COLS
    pk_cols = raw_cols + list(original.PK_IDX) + ["pk_mean120"]
    cutoff_frames = data.scenario_frames
    y = m.target60.to_numpy(float)
    dy = y - baseline
    has = m.has60.to_numpy(bool)
    work = {}
    k = a.fold
    for scope, times in (("broad", ("strict",)), ("legacy_common", ("strict", *TIMING))):
        tr, te, ti, va = [arr[has[arr]] for arr in fold_splits(w, k, original, scope)]
        for learner in LEARNERS:
            configs = sample_configs(learner, np.random.default_rng(3000 + k))[:(20 if learner == "ridge" else 10)]
            for timing in times:
                details = cutoff_frames[timing]
                for arm, cols in zip(ARMS, ([], raw_cols, pk_cols)):
                    if arm == "base" and timing != "strict":
                        continue
                    X = pd.concat([base, details[cols]], axis=1)
                    scaler = Standardizer().fit(X.iloc[ti])
                    xi = scaler.transform(X.iloc[ti])
                    best = np.inf
                    chosen = None
                    for config in configs:
                        model = make(learner, config, a.threads).fit(xi, dy[ti])
                        p = predict_tab(model, scaler, X.iloc[va], baseline[va], original.CLIP)
                        loss = np.mean((p - y[va]) ** 2)
                        if loss < best:
                            best, chosen = loss, config
                    scaler = Standardizer().fit(X.iloc[tr])
                    model = make(learner, chosen, a.threads).fit(scaler.transform(X.iloc[tr]), dy[tr])
                    p = predict_tab(model, scaler, X.iloc[te], baseline[te], original.CLIP)
                    label = f"{scope}__{learner}__{timing}__{arm}"
                    base_error[label] = put(len(w), te, (p - y[te]) ** 2)
                    picked.append(dict(fold=k, scope=scope, learner=learner, timing=timing, arm=arm,
                                       n_train=len(tr), n_val=len(va), n_test=len(te), config=chosen))
                    if scope == "broad" and arm != "base":
                        work[label] = (model, scaler, cols, te)
                print(f"tabular fold {k} {scope} {learner} {timing}", flush=True)
    # Corrupt only test rows in this fold. Draws are global-ID keyed and identical across all folds.
    engine = data.subset(np.flatnonzero(m.fold.eq(k)))
    te_to_local = pd.Series(np.arange(len(engine.meta)), index=np.flatnonzero(m.fold.eq(k)))
    for scenario in STRESS:
        sq = {label: [] for label in work}
        for seed in range(9000, 9010):
            bad, _, _, _ = engine.build(0, scenario, seed)
            for label, (model, scaler, cols, te) in work.items():
                source = bad.iloc[te_to_local.loc[te].to_numpy()].set_axis(te)
                X_bad = pd.concat([base.iloc[te], source[cols]], axis=1)
                p = predict_tab(model, scaler, X_bad, baseline[te], original.CLIP)
                sq[label].append((p - y[te]) ** 2)
        for label, values in sq.items():
            base_error[label + "__" + scenario] = put(len(w), work[label][-1], np.mean(values, axis=0))
        print(f"tabular fold {k} {scenario}", flush=True)

    np.savez_compressed(a.scratch / f"tab_fold{k}.npz", **base_error)
    write_json(a.scratch / f"tab_config{k}.json", picked)


def put(size, indices, values):
    out = np.full(size, np.nan, dtype=np.float64)
    out[indices] = values
    return out


def collect(a, group):
    files = [np.load(a.scratch / f"{group}_fold{k}.npz") for k in range(5)]
    out = {}
    for label in files[0].files:
        arr = np.array([f[label] for f in files])
        valid = np.isfinite(arr)
        assert (valid.sum(0) <= 1).all()
        out[label] = np.where(valid.any(0), np.nansum(arr, axis=0), np.nan)
    for f in files:
        f.close()
    return out


def contrast(meta, mask, a, b, category, model, contrast_name, cohort):
    selected = mask & meta.person_insulin.to_numpy(bool)
    assert np.array_equal(np.isfinite(a[selected]), np.isfinite(b[selected]))
    take = selected & np.isfinite(a)
    people, ix = np.unique(meta.person.to_numpy()[take], return_inverse=True)
    n = np.bincount(ix)
    if len(people) < 2:
        return None
    s_a = np.bincount(ix, weights=a[take])
    s_b = np.bincount(ix, weights=b[take])
    draw = np.random.default_rng(SEED).integers(len(n), size=(BOOT, len(n)))
    nc = n[draw].sum(1)
    diffs = np.sqrt(s_a[draw].sum(1)/nc) - np.sqrt(s_b[draw].sum(1)/nc)
    person_diff = np.sqrt(s_a/n) - np.sqrt(s_b/n)
    ra, rb = np.sqrt(a[take].mean()), np.sqrt(b[take].mean())
    low, high = np.quantile(diffs, [.025, .975])
    pl, ph = np.quantile(person_diff[draw].mean(1), [.025, .975])
    return dict(group=category, model=model, contrast=contrast_name, cohort=cohort, windows=int(take.sum()),
                people=len(n), rmse_added=ra, rmse_reference=rb, delta=ra-rb, lo=low, hi=high,
                person_mean_delta=person_diff.mean(), person_lo=pl, person_hi=ph,
                people_lower_error=int((person_diff < 0).sum()))


def aggregate_tabular(a, prepared, _original):
    w = prepared[0]
    m = w.meta
    errors = collect(a, "tab")
    out = []
    for learner in LEARNERS:
        broad = partial(contrast, m, category="main", model=learner)
        strict = lambda arm: errors[f"broad__{learner}__strict__{arm}"]
        for name, mask in (("broad", m.broad), ("legacy_overlap", m.legacy_common),
                           ("24h_complete", m.broad & m.lookback_complete),
                           ("intervening_events", m.broad & m.intervening_event)):
            for arm, ref in (("raw", "base"), ("pk", "raw")):
                out.append(broad(mask, strict(arm), strict(ref), contrast_name=arm + "-" + ref, cohort=name))
        for timing in ("strict", *TIMING):
            pred = lambda arm, t=timing: errors[f"legacy_common__{learner}__{t}__{arm}"]
            reference = errors[f"legacy_common__{learner}__strict__base"]
            for arm, ref in (("raw", "base"), ("pk", "raw")):
                out.append(contrast(m, m.legacy_common, pred(arm), reference if ref == "base" else pred(ref),
                                    "cutoff", learner, f"{timing}:{arm}-{ref}", "legacy_overlap"))
            if timing != "strict":
                for arm in ("raw", "pk"):
                    p0 = errors[f"legacy_common__{learner}__strict__{arm}"]
                    out.append(contrast(m, m.legacy_common, pred(arm), p0,
                                        "cutoff", learner, f"{timing}-strict:{arm}", "legacy_overlap"))
        for scenario in STRESS:
            for arm in ("raw", "pk"):
                noisy = errors[f"broad__{learner}__strict__{arm}__{scenario}"]
                out.append(contrast(m, m.broad, noisy, strict(arm), "corruption", learner,
                                    scenario + "-clean:" + arm, "broad"))
    pd.DataFrame([r for r in out if r is not None]).to_csv(a.out / "tabular_effects.csv", index=False)
    write_json(a.out / "tabular_configurations.json",
               [row for k in range(5) for row in json.loads((a.scratch / f"tab_config{k}.json").read_text())])


def ridge_reproduction(a, prepared, ds, original):
    from treatment_inputs import clinical
    _, _, _, _, _, (_, legacy_base, legacy, original_features, _) = prepared
    w = original.no_wearables(ds.load("shanghai", sensor="libre"))
    assert len(w) == int(legacy_base.sum())
    w = merge_features(w, original_features).subset(np.flatnonzero(legacy))
    with zipfile.ZipFile(a.archive) as archive:
        cli = clinical(io.BytesIO(archive.read("Shanghai_T2DM_Summary.xlsx")))
    w.meta["duration"] = w.meta.sid.map(cli.duration)
    audit = prepared[0].meta[["person", "fold"]].drop_duplicates().set_index("person").fold
    w.meta["fold"] = w.meta.person.astype(str).map(audit)
    assert w.meta.fold.notna().all()
    scores = np.full_like(w.tgt_g, np.nan)
    for k in range(5):
        te = np.flatnonzero(w.meta.fold.eq(k))
        tr = np.flatnonzero(w.meta.fold.ne(k))
        scores[te], _ = original.run_tab("ridge", w.subset(tr), w.subset(te), a.threads, k)
    valid, pred, y = original.horizon_errors(w, scores, 60)
    valid &= w.meta.person_insulin.to_numpy(bool)
    old = pd.read_csv(a.repo / "results/treatment/m2_results.csv")
    reference = old[(old.population == "insulin") & (old.model == "ridge") & (old.horizon == 60)].iloc[0]
    calculated = float(np.sqrt(np.mean((pred[valid] - y[valid]) ** 2)))
    result = dict(n=int(valid.sum()), people=w.meta.loc[valid, "person"].nunique(), rmse=calculated,
                  archived_rmse=float(reference.rmse), delta=calculated - float(reference.rmse))
    write_json(a.out / "legacy_ridge_check.json", result)
    print(result, flush=True)


def ode(a, prepared, original):
    import torch
    from model_hybrid import predict, train_model
    from treatment_hybrid_model import HybridM2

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
    w, _, strict, exo, agi, _ = prepared
    k = a.fold
    _, te, ti, va = fold_splits(w, k, original, "broad")
    cfg = dict(hidden=16, lr=.006, batch=256, lam_ode=.1, lam_basal=.1, wd=0.,
               hyper_scale=1., val_cold=True)
    logs = []
    errors = {}
    for arm in ("neutral", "channels", "physical"):
        t = time.perf_counter()
        use = strict.assign(**dict.fromkeys(original.INS_COLS, 0.)) if arm == "neutral" else strict
        ww = merge_features(w, use)
        inputs = exo if arm != "neutral" else np.zeros_like(exo)
        ag = agi if arm != "neutral" else np.zeros_like(agi)
        B = original.BuilderM2(ww.subset(ti), "full")
        Ttr = B(ww.subset(ti), inputs[ti], ag[ti])
        Tva = B(ww.subset(va), inputs[va], ag[va])
        Tte = B(ww.subset(te), inputs[te], ag[te])
        dims = tuple(Ttr[c].shape[1] for c in ("xs", "xc", "xw"))
        torch.manual_seed(0)
        model = InsulinGate(dims, cfg, arm == "physical")
        model, val, epochs = train_model(model, Ttr, Tva, cfg, seed=0, max_epochs=10, patience=3)
        p = predict(model, Tte, cold=True)
        ok, pred, target = original.horizon_errors(ww.subset(te), p, 60)
        assert np.array_equal(ok, ww.meta.has60.iloc[te])
        assert np.isfinite(p).all()
        errors[arm] = put(len(w), te[ok], (pred[ok] - target[ok]) ** 2)
        logs.append(dict(fold=k, arm=arm, epochs=epochs, inner_rmse=val, elapsed_s=time.perf_counter()-t))
        np.savez_compressed(a.scratch / f"ode_fold{k}.npz", **errors)
        write_json(a.scratch / f"ode_config{k}.json", logs)
        print(logs[-1], flush=True)


def aggregate_ode(a, prepared, _original):
    m = prepared[0].meta
    errors = collect(a, "ode")
    out = [contrast(m, m.broad, errors[arm], errors[ref], "ode_gate", "hybrid_ode",
                    f"{arm}-{ref}", "broad") for arm, ref in
           (("channels", "neutral"), ("physical", "channels"), ("physical", "neutral"))]
    pd.DataFrame(out).to_csv(a.out / "ode_effects.csv", index=False)
    write_json(a.out / "ode_training.json",
               [row for k in range(5) for row in json.loads((a.scratch / f"ode_config{k}.json").read_text())])


def dispatch(a, ds, prep, original, merge):
    from __main__ import prepare
    cache = a.scratch / "prepared.joblib"
    if a.task == "prepare":
        joblib.dump(prepare(a, ds, prep, original, merge), cache)
        return
    prepared = joblib.load(cache)
    if a.task == "ridge-reproduction":
        ridge_reproduction(a, prepared, ds, original)
    elif a.task == "tabular":
        tabular(a, prepared, original)
    elif a.task == "tab-aggregate":
        aggregate_tabular(a, prepared, original)
    elif a.task == "ode":
        ode(a, prepared, original)
    elif a.task == "ode-aggregate":
        aggregate_ode(a, prepared, original)
    elif a.task in {"verify", "weight-matched", "weight-aggregate"}:
        from cohort_checks import rebuild_cohort, verify_ridge, weight_matched, weight_aggregate
        if a.task == "verify":
            rebuild_cohort(a, prepared, ds, original)
            verify_ridge(a, prepared, original)
        elif a.task == "weight-matched":
            weight_matched(a, prepared, original)
        else:
            weight_aggregate(a, prepared)
