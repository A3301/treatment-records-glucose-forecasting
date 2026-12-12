"""Strict mealtime cohort of ShanghaiT2DM: windows, treatment records stamped at or before t0, audit counts."""
import argparse
import copy
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

BOOT = 5000
SEED = 2626
JITTER_SEEDS = range(9000, 9010)
PK_INDICES = (144, 168, 192, 216, 240)


def setup(repo, scratch):
    for path in ("src", "src/treatment", "src/baselines"):
        sys.path.insert(0, str(repo / path))
    import dataset
    import treatment_inputs
    import run_treatment_hybrid
    from meal_windows import MERGE_MIN
    dataset.PROC = scratch
    treatment_inputs.ROOT = scratch.parent.parent
    run_treatment_hybrid.ROOT = scratch.parent.parent
    return dataset, treatment_inputs, run_treatment_hybrid, MERGE_MIN


def prepare(a, ds, prep, original, merge_min):
    import insulin_events as ev
    import insulin_pk as pk

    a.scratch.mkdir(parents=True, exist_ok=True)
    for filename in ("shanghai_windows.npz", "shanghai_windows.parquet"):
        p = a.processed / filename
        q = a.scratch / filename
        if p.resolve() != q.resolve():
            q.write_bytes(p.read_bytes())

    w = original.no_wearables(ds.load("shanghai", eligible_only=False, sensor="libre"))
    assert not w.meta.duplicated(["sid", "meal_idx"]).any()
    meal_cols = ["sid", "t_meal", "meal_idx", "n_merged", *ds.MACROS]
    w.meta[meal_cols].to_parquet(a.scratch / "shanghai_meals.parquet", index=False)
    events = []
    audits = []
    meal_latest = {}
    meal_first = {}
    meal_count = {}
    raw_layout = set()
    rules = ev.load_rules(a.repo / "configs/shanghai_drug_classes.csv")
    archive_hash = hashlib.md5(a.archive.read_bytes()).hexdigest()
    assert archive_hash == "4bfb61cfa506b48155fd9e841ee48e21", archive_hash
    with zipfile.ZipFile(a.archive) as archive:
        clin = prep.clinical(io.BytesIO(archive.read("Shanghai_T2DM_Summary.xlsx")))
        for name in sorted(archive.namelist()):
            if not name.startswith("Shanghai_T2DM/") or not name.lower().endswith((".xls", ".xlsx")):
                continue
            sid = Path(name).stem
            frame = pd.read_excel(io.BytesIO(archive.read(name)))
            raw_layout.update(frame.columns.astype(str))
            events.extend(ev.file_events(frame, sid, rules, audits))
            tcol = next(c for c in frame.columns if str(c).lower().startswith("date"))
            dcol = next(c for c in frame.columns if str(c).lower().startswith("dietary"))
            ts = pd.to_datetime(frame.loc[frame[dcol].notna(), tcol], errors="coerce").dropna().sort_values()
            first = None
            idx = -1
            for t in ts:
                if first is None or (t - first).total_seconds() > 60 * merge_min:
                    idx += 1
                    first = t
                    meal_first[sid, idx] = t
                    meal_count[sid, idx] = 0
                meal_latest[sid, idx] = t
                meal_count[sid, idx] += 1

    E = pd.DataFrame(events).sort_values(["sid", "t", "kind"]).reset_index(drop=True)
    old = pd.read_parquet(a.processed / "shanghai_insulin_events.parquet")
    pd.testing.assert_frame_equal(E, old, check_dtype=False)
    key = list(zip(w.meta.sid, w.meta.meal_idx))
    assert len(key) == len(meal_first)
    assert np.array_equal(np.asarray([meal_first[k] for k in key], dtype="datetime64[ns]"),
                          w.meta.t_meal.to_numpy(dtype="datetime64[ns]"))
    assert np.array_equal([meal_count[k] for k in key], w.meta.n_merged)
    m = w.meta
    m["late_meal_component"] = pd.to_datetime([meal_latest[k] for k in key]).to_numpy() > m.t0
    m["duration"] = m.sid.map(clin.duration)
    m["fold"] = m.person.astype(str).map(json.loads((a.repo / "configs/folds_shanghai.json").read_text()))
    assert m.fold.notna().all() and (m.groupby("person").fold.nunique() == 1).all()
    m["person"] = m.person.astype(str)

    valid_hist = ((m.libre_delta <= 10) & np.isfinite(w.hist_g).all(1)
                  & (m.alt_hist_obs_frac >= .8 / 3) & ~m.qc_bad)
    enough_targets = w.tgt_mask.sum(1) >= 4
    scoreable = valid_hist & enough_targets
    legacy_base = scoreable & ~m.future_meal_within_120
    assert int(legacy_base.sum()) == 3520
    calc_pk = pk.load_pk(a.repo / "configs/insulin_pk.csv")
    taus = pk.class_taus(calc_pk)
    exo_old, agi_old, f_old = prep.window_inputs(m.loc[legacy_base].reset_index(drop=True), E, clin, calc_pk, taus)
    m["legacy"] = False
    legacy = m.loc[legacy_base, "macro_complete"].to_numpy() & ~f_old.excl_iv & ~f_old.excl_future_dose
    m.loc[legacy_base, "legacy"] = legacy.to_numpy()
    assert int(m.legacy.sum()) == 2750 and int((m.legacy & m.person_insulin).sum()) == 1498
    assert m.loc[m.legacy & m.person_insulin, "person"].nunique() == 59

    designed = scoreable & m.macro_complete & ~m.late_meal_component
    w = w.subset(np.flatnonzero(designed))
    meta = w.meta
    data = FeatureEngine(E, clin, meta, pk, calc_pk, taus, prep, original,
                         pd.read_parquet(a.scratch / "shanghai_meals.parquet"))
    strict, exo, agi, coverage = data.build(0)
    plus, _, _, _ = data.build(15)
    old_features = f_old.loc[legacy].reset_index(drop=True)
    # Compare recreated features on the shared legacy rows by the original key.
    lookup = m.loc[m.legacy, ["sid", "meal_idx"]].reset_index(drop=True)
    lookup["legacy_row"] = np.arange(len(lookup))
    idx = meta[["sid", "meal_idx"]].merge(lookup, how="left", on=["sid", "meal_idx"]).legacy_row
    np.testing.assert_allclose(plus.loc[idx.notna(), original.INS_COLS],
                               old_features.iloc[idx.dropna().astype(int)][original.INS_COLS], atol=1e-6)
    assert not (meta.legacy & coverage.iv_prior).any()
    meta["broad"] = ~coverage.iv_prior
    meta["lookback_complete"] = coverage.lookback_complete
    meta["intervening_event"] = (coverage.future_any_bolus | coverage.future_iv | meta.future_meal_within_120)
    meta["legacy_common"] = meta.legacy & meta.broad
    meta["target60"] = native(w, 60)[1]
    meta["has60"] = native(w, 60)[0]
    eligible_i = meta.person_insulin & meta.has60
    legacy_i = eligible_i & meta.legacy_common
    broad_i = eligible_i & meta.broad
    old_ins = m.loc[m.legacy & m.person_insulin, ["sid", "meal_idx"]]
    audit_counts = {
        "windows_all": len(m), "raw_treatment_rows_parsed": len(E),
        "raw_field_count_distinct": len(raw_layout),
        "legacy_libre_windows": int(legacy_base.sum()), "legacy_total": int(m.legacy.sum()),
        "legacy_insulin": len(old_ins),
        "legacy_merged_with_component_after_t0_insulin": int((m.legacy & m.person_insulin & m.late_meal_component).sum()),
        "legacy_comparable_insulin": int(legacy_i.sum()), "legacy_comparable_persons": int(meta.loc[legacy_i, "person"].nunique()),
        "legacy_post_t0_bolus": int((legacy_i & coverage.bolus_next15).sum()),
        "legacy_post_t0_drug": int((legacy_i & coverage.drug_next15).sum()),
        "legacy_treatment_vector_changed_plus15": int((legacy_i & (strict[original.INS_COLS] != plus[original.INS_COLS]).any(axis=1)).sum()),
        "legacy_drug_class_changed_plus15": int((legacy_i & (strict[prep_drug_features(original)] != plus[prep_drug_features(original)]).any(axis=1)).sum()),
        "legacy_meal_agi_changed_plus15": int((legacy_i & strict.agi_now.ne(plus.agi_now)).sum()),
        "broad_total_scored": int((meta.broad & meta.has60).sum()), "broad_insulin_scored": int(broad_i.sum()),
        "broad_insulin_persons": int(meta.loc[broad_i, "person"].nunique()),
        "broad_added_vs_legacy_insulin_scored": int((broad_i & ~meta.legacy).sum()),
        "broad_intervening_event_insulin_scored": int((broad_i & meta.intervening_event).sum()),
        "broad_visible_nonlong_meal_dose_insulin": int((broad_i & strict.meal_dose_iu.gt(0)).sum()),
        "broad_without_recorded_dose_pump_drug_insulin": int((broad_i & ~coverage.any_input_event).sum()),
        "broad_incomplete_24h_insulin_scored": int((broad_i & ~meta.lookback_complete).sum()),
        "broad_event_onset_target_offsets_minutes": sorted((60 - meta.loc[broad_i, "libre_delta"]).astype(int).unique().tolist()),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    hashes = {n: hashlib.sha256((a.processed / n).read_bytes()).hexdigest()
              for n in ("shanghai_windows.npz", "shanghai_windows.parquet", "shanghai_insulin_events.parquet")}
    hashes["frozen_folds"] = hashlib.sha256((a.repo / "configs/folds_shanghai.json").read_bytes()).hexdigest()
    write_json(a.out / "audit.json", {"counts": audit_counts, "input_sha256": hashes, "figshare_v5_md5": archive_hash})
    print(json.dumps(audit_counts, ensure_ascii=False), flush=True)
    data.scenario_frames = {"strict": strict, "plus15": plus, "minus15": data.build(-15)[0]}
    return w, data, strict, exo, agi, (m, legacy_base, legacy, f_old, exo_old)


def prep_drug_features(original):
    return [c for c in original.INS_COLS if c.startswith("drug_")]


class FeatureEngine:
    def __init__(self, events, clin, meta, pk, spec, taus, prep, original, meals):
        self.meta = meta
        self.pk = pk
        self.spec = spec
        self.taus = taus
        self.prep = prep
        self.original = original
        self.events = []
        self.meals = []
        self.weight = []
        meal_groups = {sid: g.t_meal.to_numpy(dtype="datetime64[ns]") for sid, g in meals.groupby("sid")}
        for sid, t in zip(meta.sid, meta.t0):
            age = (meal_groups[sid] - np.datetime64(t, "ns")) / np.timedelta64(1, "m")
            self.meals.append(age[(age > -180) & (age <= 0)][-4:])
            weight = float(clin.weight.get(sid, np.nan))
            self.weight.append(weight if np.isfinite(weight) and weight > 0 else 65.)
        self.event_groups = {sid: g.reset_index() for sid, g in events.groupby("sid")}
        self.total_events = len(events)

    def __getstate__(self):
        return {k: v for k, v in vars(self).items() if k not in {"pk", "prep", "original"}}

    def __setstate__(self, state):
        import insulin_pk
        import treatment_inputs
        import run_treatment_hybrid
        self.__dict__.update(state)
        self.pk, self.prep, self.original = insulin_pk, treatment_inputs, run_treatment_hybrid

    def subset(self, idx):
        sub = copy.copy(self)
        sub.meta = self.meta.iloc[idx].reset_index(drop=True)
        sub.meals = [self.meals[i] for i in idx]
        sub.weight = [self.weight[i] for i in idx]
        return sub

    def build(self, cutoff, scatter=None, seed=None):
        if scatter is not None and cutoff != 0:
            raise ValueError("Corrupt only records visible at t0")
        rng = np.random.default_rng(seed)
        drop = np.zeros(self.total_events, dtype=bool)
        shifts = np.zeros(self.total_events, dtype=int)
        if scatter in ("drop10", "drop30"):
            drop = rng.random(self.total_events) < int(scatter[-2:]) / 100
        if scatter == "jitter15":
            shifts = rng.choice([-15, 15], self.total_events)

        n = len(self.meta)
        exo = np.zeros((n, len(self.prep.GRID)), np.float32)
        agi = np.zeros((n, 4), np.float32)
        features = []
        audit = []
        for i, (sid, t0) in enumerate(zip(self.meta.sid, self.meta.t0)):
            e = self.event_groups[sid]
            dt = (e.t - t0).dt.total_seconds().to_numpy() / 60
            kind = e.kind.to_numpy()
            cls = e.cls.to_numpy()
            ids = e["index"].to_numpy()
            bst = dt[kind == "record_start"].min()
            bol = np.isin(kind, ["sc", "csii_bolus"])
            iv = kind == "iv"
            med = kind == "drug"
            original_bolus = dt[bol]
            visible_bol = bol & (dt <= cutoff) & ~drop[ids]
            corrupt_dt = dt + shifts[ids] * bol
            if scatter == "jitter15":
                visible_bol &= (corrupt_dt <= 0) & (corrupt_dt >= bst)
            use = visible_bol & (corrupt_dt > -1440)
            long = cls == "insulin_long"
            bol_short = use & ~long
            doses = [(float(t), *vals) for t, vals in zip(corrupt_dt[bol_short], e.loc[bol_short,
                     ["iu", "rapid_frac", "regular_frac", "nph_frac"]].to_numpy(float))]
            ld = e.loc[use & long, "iu"].sum()
            basal_ix = np.flatnonzero((kind == "csii_basal") & (dt <= min(0, cutoff)) & (dt > -1440))
            pump = float(e.rate_iu_h.iloc[basal_ix[-1]]) if len(basal_ix) else 0.
            exo[i] = self.pk.exo_concentration(self.prep.GRID, doses, ld / 1440 + pump / 60,
                                               self.weight[i], self.spec, self.taus)
            drug = med & (dt <= cutoff) & (dt > -1440)
            agi_dts = dt[(cls == "agi") & med & (dt <= cutoff)]
            for j, tm in enumerate(self.meals[i]):
                agi[i, j] = ((agi_dts >= tm - 30) & (agi_dts <= tm + 15)).any()
            seen = corrupt_dt[visible_bol]
            feat = {
                "long_daily_iu": float(ld), "pump_rate_iuh": pump,
                "min_since_bolus": float(min(1440, -max(seen))) if len(seen) else 1440.,
                "meal_dose_iu": float(e.loc[bol_short & (corrupt_dt >= -30), "iu"].sum()),
                "agi_now": float(agi[i, len(self.meals[i]) - 1]) if len(self.meals[i]) else 0.,
            }
            for component in self.prep.COMP:
                for hours in (1, 3, 6):
                    ix = bol_short & (corrupt_dt > -60 * hours)
                    feat[f"{component}_iu_{hours}h"] = float((e.loc[ix, "iu"] * e.loc[ix, f"{component}_frac"]).sum())
            for d in self.prep.DRUGS:
                feat[f"drug_{d}"] = float((drug & (cls == d)).any())
            for key, ind in zip(self.original.PK_IDX, PK_INDICES):
                feat[key] = float(exo[i, ind])
            feat["pk_mean120"] = float(exo[i, 144:].mean())
            features.append(feat)
            audit.append({
                "iv_prior": bool((iv & (dt >= -360) & (dt <= 0)).any()),
                "future_iv": bool((iv & (dt > 0) & (dt <= 120)).any()),
                "future_any_bolus": bool(((original_bolus > 0) & (original_bolus <= 120)).any()),
                "bolus_next15": bool(((original_bolus > 0) & (original_bolus <= 15)).any()),
                "drug_next15": bool((med & (dt > 0) & (dt <= 15)).any()),
                "lookback_complete": bst <= -1440,
                "any_input_event": bool(use.any() or len(basal_ix) or drug.any()),
            })
        return pd.DataFrame(features), exo, agi, pd.DataFrame(audit)


def native(w, h):
    j = (h - np.nan_to_num(w.meta.libre_delta.to_numpy()).astype(int)) // 5 - 1
    r = np.arange(len(w))
    return w.tgt_mask[r, j], w.tgt_g[r, j], j


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str), encoding="utf-8")


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "processed", "archive", "scratch", "out"):
        p.add_argument("--" + name, required=True, type=lambda v: Path(v).resolve())
    p.add_argument("task", choices=["prepare", "tabular", "tab-aggregate", "ridge-reproduction", "ode", "ode-aggregate",
                                    "verify", "weight-matched", "weight-aggregate"])
    p.add_argument("--fold", type=int, choices=range(5))
    p.add_argument("--threads", type=int, default=2)
    return p


if __name__ == "__main__":
    a = parser().parse_args()
    ds, prep, original, merge = setup(a.repo, a.scratch)
    from cv_models import dispatch
    dispatch(a, ds, prep, original, merge)
