"""Phase 2 preprocessing: leak-free native CGM readings, 5-min grid, meal merging/QC, meal-anchored windows, folds.

Leakage rules implemented here
- CGMacros 1-min CGM series are linear interpolations between native readings (Libre 15 min, Dexcom 5 min).
  Intermediate minutes contain the NEXT reading -> only native readings are used. Native readings are found
  as the minute phase (per 6-h block) at which values are integers (sensors report integer mg/dL).
- Every observation is placed on the 5-min grid at the CEILING grid time (available only after it was measured).
- HR / activity are aggregated over (t-5min, t] and labelled at t (right edge).
- Meal time t_meal -> forecast origin t0 = ceil to grid. Inputs use data at times <= t0 only.
- Post-meal labels (iAUC, peak) are computed for evaluation only and are never inputs.

Outputs (data/processed/)
  {ds}_grid.parquet      sid, t, glucose (primary sensor), glucose_alt (secondary sensor, CGMacros: Libre), hr, act
  {ds}_meals.parquet     merged meals with QC flags
  {ds}_windows.parquet   one row per meal window: meta + flags + G2 labels
  {ds}_windows.npz       arrays: hist_g [N,37], hist_mask, hist_hr, hist_act, tgt_g [N,24], tgt_mask (+ Libre variants)
  configs/folds_cgmacros.json  person-level stratified 5-fold assignment (seed 0)
  results/meal_windows/prep_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

SEED = 0
ROOT = Path(__file__).resolve().parents[1]
CG = ROOT / "data/raw/cgmacros_1.0.0/extracted/cgmacros-a-scientific-dataset-for-personalized-nutrition-and-diet-monitoring-1.0.0/CGMacros_dateshifted365/CGMacros"
BI_RAW = ROOT / "data/raw/big-ideas-glycemic-wearable_1.1.3/extracted/big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3"
BI = ROOT / "data/interim/bigideas"
OUT = ROOT / "data/processed"
RES = ROOT / "results/meal_windows"
OUT.mkdir(parents=True, exist_ok=True)
RES.mkdir(parents=True, exist_ok=True)

STEP = 5                      # grid step (min)
HIST = 180                    # history length (min) -> 37 points incl. t0
HOR = 120                     # forecast horizon (min) -> 24 points t0+5..t0+120
MAX_GAP_FILL = 20             # max history gap (min) filled by linear interpolation (past-only)
MIN_HIST_OBS = 0.8            # min fraction of observed history points
MERGE_MIN = 30                # meals within 30 min of the group's first meal are merged
CONTEXT_DAYS = 3              # personalisation context = first 3 days; evaluation days >= 3
MACROS = ["kcal", "carbs", "protein", "fat", "fiber"]
NH, NT = HIST // STEP + 1, HOR // STEP


def ada_group(a1c):
    if pd.isna(a1c):
        return "unknown"
    return "healthy" if a1c < 5.7 else ("prediabetes" if a1c < 6.5 else "T2D")


# ----------------------------------------------------------------------------- native CGM readings
def native_readings(s: pd.Series, period: int, block_min: int = 360) -> tuple[pd.Series, dict]:
    """Recover native readings from a 1-min linearly interpolated series.

    For each block of `block_min` minutes, choose the minute phase (mod `period`) whose values are most
    often integers; accept the block if int-fraction >= 0.9 and margin to the next phase >= 0.3.
    """
    s = s.dropna()
    if s.empty:
        return s, {"blocks": 0, "resolved": 0}
    m = ((s.index - s.index[0]).total_seconds() // 60).astype(int).to_numpy()
    isint = np.isclose(s.to_numpy(), np.round(s.to_numpy()), atol=1e-6)
    blk = m // block_min
    keep = np.zeros(len(s), bool)
    n_blk = n_ok = 0
    for b in np.unique(blk):
        idx = np.flatnonzero(blk == b)
        ph = m[idx] % period
        fr = np.array([isint[idx][ph == p].mean() if (ph == p).any() else 0 for p in range(period)])
        order = np.argsort(fr)[::-1]
        n_blk += 1
        if fr[order[0]] >= 0.9 and fr[order[0]] - fr[order[1]] >= 0.3:
            n_ok += 1
            sel = idx[ph == order[0]]
            keep[sel[isint[sel]]] = True   # native sensor values are integers; drop interpolated leftovers
    return s[keep], {"blocks": n_blk, "resolved": n_ok}


def to_grid_ceil(ts: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(ts).ceil(f"{STEP}min")


def right_label_agg(series: pd.Series, how: str) -> pd.Series:
    """Aggregate over (t-5, t] labelled at t."""
    return series.resample(f"{STEP}min", label="right", closed="right").agg(how)


# ----------------------------------------------------------------------------- meal QC + merging
def qc_meals(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    atw = 4 * m.carbs.fillna(0) + 4 * m.protein.fillna(0) + 9 * m.fat.fillna(0)
    m["atwater_kcal"] = atw
    m["qc_fiber_gt_carbs"] = m.fiber > m.carbs
    complete = m[["carbs", "protein", "fat"]].notna().all(axis=1)  # e.g. BIG IDEAs 003 has no fat column
    m["qc_energy_mismatch"] = complete & (m.kcal > 100) & (((atw - m.kcal).abs() / m.kcal) > 0.5)
    m["qc_extreme"] = (m.carbs > 300) | (m.fat > 200) | (m.protein > 200) | (m.kcal > 2500)
    m.loc[m.qc_fiber_gt_carbs, "fiber"] = np.nan   # fiber is part of carbohydrate; impossible value -> missing
    m["qc_bad"] = m.qc_energy_mismatch | m.qc_extreme
    return m


def merge_meals(m: pd.DataFrame) -> pd.DataFrame:
    m = m.sort_values("t_meal").reset_index(drop=True)
    gid, first, g = [], None, -1
    for t in m.t_meal:
        if first is None or (t - first).total_seconds() / 60 > MERGE_MIN:
            g += 1
            first = t
        gid.append(g)
    m["grp"] = gid
    agg = {c: (lambda s: s.sum(min_count=1)) for c in MACROS}
    agg.update(t_meal=("min"), qc_bad=("max"), qc_fiber_gt_carbs=("max"))
    out = m.groupby("grp").agg(agg)
    out["n_merged"] = m.groupby("grp").size()
    if "meal_type" in m:
        out["meal_type"] = m.groupby("grp").meal_type.first()
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------- loaders
def load_cgmacros():
    bio = pd.read_csv(CG / "bio.csv")
    bio.columns = [c.strip() for c in bio.columns]
    bio["sid"] = bio["subject"].astype(int).map("{:03d}".format)
    bio["group"] = bio["A1c PDL (Lab)"].map(ada_group)
    grids, meals, nat_info = [], [], []
    for f in sorted(CG.glob("CGMacros-*/CGMacros-*.csv")):
        sid = f.stem[-3:]
        d = pd.read_csv(f)
        d.columns = [c.strip() for c in d.columns]
        d["Timestamp"] = pd.to_datetime(d["Timestamp"])
        d = d.set_index("Timestamp").sort_index()
        dex, i1 = native_readings(d["Dexcom GL"], 5)
        lib, i2 = native_readings(d["Libre GL"], 15)
        nat_info.append(dict(sid=sid, dex_n=len(dex), dex_blocks=i1["blocks"], dex_resolved=i1["resolved"],
                             lib_n=len(lib), lib_blocks=i2["blocks"], lib_resolved=i2["resolved"]))
        t0, t1 = d.index.min().ceil("5min"), d.index.max().ceil("5min")
        grid = pd.DataFrame(index=pd.date_range(t0, t1, freq=f"{STEP}min"))
        grid["glucose"] = pd.Series(dex.values, index=to_grid_ceil(dex.index)).groupby(level=0).last()
        grid["glucose_alt"] = pd.Series(lib.values, index=to_grid_ceil(lib.index)).groupby(level=0).last()
        grid["hr"] = right_label_agg(d["HR"], "mean")
        grid["act"] = right_label_agg(d["Calories (Activity)"], "sum") if "Calories (Activity)" in d else np.nan
        if "Calories (Activity)" in d:  # sum of all-NaN minutes is 0 -> restore NaN
            cnt = right_label_agg(d["Calories (Activity)"], "count")
            grid.loc[cnt.reindex(grid.index).fillna(0).to_numpy() == 0, "act"] = np.nan
        grid = grid.rename_axis("t").reset_index()
        grid.insert(0, "sid", sid)
        grids.append(grid)
        mt = d["Meal Type"].str.strip().str.lower().replace({"snacks": "snack", "snack 1": "snack"})
        mm = d.loc[mt.notna(), ["Calories", "Carbs", "Protein", "Fat", "Fiber"]].copy()
        mm.columns = MACROS
        mm["meal_type"] = mt[mt.notna()]
        mm = mm.rename_axis("t_meal").reset_index()
        mm.insert(0, "sid", sid)
        meals.append(mm)
    return pd.concat(grids, ignore_index=True), pd.concat(meals, ignore_index=True), bio, pd.DataFrame(nat_info)


def load_bigideas():
    demo = pd.read_csv(BI_RAW / "Demographics.csv")
    demo["sid"] = demo["ID"].astype(int).map("{:03d}".format)
    demo["group"] = demo["HbA1c"].map(ada_group)
    grids, meals = [], []
    for sdir in sorted(p for p in BI.iterdir() if p.is_dir()):
        sid = sdir.name
        g = pd.read_parquet(sdir / "dexcom.parquet").dropna(subset=["glucose"])
        hr = pd.read_parquet(sdir / "hr_1min.parquet").set_index("minute")["hr_mean"]
        acc = pd.read_parquet(sdir / "acc_1min.parquet").set_index("minute")["acc_enmo_mean"]
        # 1-min summaries are labelled at the minute START: values cover [m, m+1). Shift by +1 min so that a
        # right-closed 5-min bin (t-5, t] only uses data finished by t.
        hr.index = hr.index + pd.Timedelta(minutes=1)
        acc.index = acc.index + pd.Timedelta(minutes=1)
        t0, t1 = g.timestamp.min().ceil("5min"), g.timestamp.max().ceil("5min")
        grid = pd.DataFrame(index=pd.date_range(t0, t1, freq=f"{STEP}min"))
        grid["glucose"] = pd.Series(g.glucose.values, index=to_grid_ceil(g.timestamp)).groupby(level=0).last()
        grid["glucose_alt"] = np.nan
        grid["hr"] = right_label_agg(hr, "mean")
        grid["act"] = right_label_agg(acc, "mean")   # E4 ENMO (g) - NOT comparable to Fitbit kcal
        grid = grid.rename_axis("t").reset_index()
        grid.insert(0, "sid", sid)
        grids.append(grid)
        f = pd.read_parquet(sdir / "food_log.parquet").dropna(subset=["time_begin"])
        mm = pd.DataFrame({"sid": sid, "t_meal": f.time_begin, "kcal": f.calorie, "carbs": f.total_carb,
                           "protein": f.protein, "fat": f.total_fat, "fiber": f.dietary_fiber})
        meals.append(mm)
    return pd.concat(grids, ignore_index=True), pd.concat(meals, ignore_index=True), demo


# ----------------------------------------------------------------------------- windows
def build_windows(grid: pd.DataFrame, meals_m: pd.DataFrame, ds: str):
    metas, arrs = [], {k: [] for k in ["hist_g", "hist_mask", "hist_hr", "hist_act", "tgt_g", "tgt_mask",
                                       "hist_g_alt", "hist_mask_alt", "tgt_g_alt", "tgt_mask_alt"]}
    for sid, gs in grid.groupby("sid"):
        gs = gs.set_index("t").sort_index()
        start = gs.glucose.first_valid_index()
        ms = meals_m[meals_m.sid == sid].sort_values("t_meal").reset_index(drop=True)
        for i, r in ms.iterrows():
            t0 = pd.Timestamp(r.t_meal).ceil(f"{STEP}min")
            hidx = pd.date_range(t0 - pd.Timedelta(minutes=HIST), t0, freq=f"{STEP}min")
            tidx = pd.date_range(t0 + pd.Timedelta(minutes=STEP), t0 + pd.Timedelta(minutes=HOR), freq=f"{STEP}min")
            h = gs.reindex(hidx)
            tg = gs.reindex(tidx)
            prev = ms[ms.t_meal < r.t_meal]
            nxt = ms[ms.t_meal > r.t_meal]
            gap_next = (nxt.t_meal.min() - r.t_meal).total_seconds() / 60 if len(nxt) else np.inf
            gap_prev = (r.t_meal - prev.t_meal.max()).total_seconds() / 60 if len(prev) else np.inf
            prev6 = prev[prev.t_meal >= r.t_meal - pd.Timedelta(hours=6)]

            def hist_series(col):
                v = h[col]
                obs = v.notna().to_numpy()
                # past-only gap filling: interpolate inside history (both ends are <= t0), limit MAX_GAP_FILL
                filled = v.interpolate(limit=MAX_GAP_FILL // STEP, limit_area="inside")
                return filled.to_numpy(float), obs

            hg, hm = hist_series("glucose")
            hga, hma = hist_series("glucose_alt")
            # iAUC / peak over observed targets (evaluation labels only)
            tv = tg.glucose.to_numpy(float)
            tmask = ~np.isnan(tv)
            base = hg[-1] if hm[-1] else np.nan
            if tmask.sum() >= 0.8 * NT and not np.isnan(base):
                tt = np.arange(1, NT + 1) * STEP
                x = np.concatenate([[0], tt[tmask]])
                y = np.concatenate([[base], tv[tmask]]) - base
                iauc = float(np.trapezoid(np.clip(y, 0, None), x))
                peak = float(np.nanmax(tv))
            else:
                iauc = peak = np.nan
            metas.append(dict(
                ds=ds, sid=sid, meal_idx=i, t_meal=r.t_meal, t0=t0,
                day=(t0 - start).total_seconds() / 86400 if start is not None else np.nan,
                tod_h=t0.hour + t0.minute / 60, **{c: r[c] for c in MACROS},
                meal_type=r.get("meal_type", None), n_merged=int(r.n_merged), qc_bad=bool(r.qc_bad),
                min_since_prev_meal=gap_prev, carbs_prev6h=float(prev6.carbs.sum(min_count=1)) if len(prev6) else 0.0,
                min_to_next_meal=gap_next, future_meal_within_120=gap_next <= HOR,
                hist_obs_frac=float(hm.mean()), obs_at_t0=bool(hm[-1]), hist_complete=bool(~np.isnan(hg).any()),
                tgt_obs_frac=float(tmask.mean()),
                tgt_obs_30=bool(tmask[30 // STEP - 1]), tgt_obs_60=bool(tmask[60 // STEP - 1]),
                tgt_obs_90=bool(tmask[90 // STEP - 1]), tgt_obs_120=bool(tmask[120 // STEP - 1]),
                alt_obs_at_t0=bool(hma[-1]), alt_hist_obs_frac=float(hma.mean()),
                g0=base, iauc_120=iauc, peak_120=peak,
            ))
            arrs["hist_g"].append(hg); arrs["hist_mask"].append(hm)
            arrs["hist_hr"].append(h.hr.to_numpy(float)); arrs["hist_act"].append(h.act.to_numpy(float))
            arrs["tgt_g"].append(tv); arrs["tgt_mask"].append(tmask)
            arrs["hist_g_alt"].append(hga); arrs["hist_mask_alt"].append(hma)
            tva = tg.glucose_alt.to_numpy(float)
            arrs["tgt_g_alt"].append(tva); arrs["tgt_mask_alt"].append(~np.isnan(tva))
    meta = pd.DataFrame(metas)
    # Eligibility for the primary analysis
    meta["eligible"] = (meta.obs_at_t0 & meta.hist_complete & (meta.hist_obs_frac >= MIN_HIST_OBS)
                        & ~meta.qc_bad & ~meta.future_meal_within_120 & (meta.tgt_obs_frac >= 0.5))
    return meta, {k: np.asarray(v) for k, v in arrs.items()}


def main():
    summary = {}
    # ---------------- CGMacros
    grid, meals, bio, nat = load_cgmacros()
    nat.to_csv(RES / "cgmacros_native_extraction.csv", index=False)
    meals = qc_meals(meals)
    meals.to_parquet(OUT / "cgmacros_meals_raw.parquet", index=False)
    mm = pd.concat([merge_meals(g).assign(sid=s) for s, g in meals.groupby("sid")], ignore_index=True)
    mm.to_parquet(OUT / "cgmacros_meals.parquet", index=False)
    grid.to_parquet(OUT / "cgmacros_grid.parquet", index=False)
    meta, arrs = build_windows(grid, mm, "cgmacros")
    meta = meta.merge(bio[["sid", "group", "Age", "Gender", "BMI", "A1c PDL (Lab)", "Fasting GLU - PDL (Lab)"]]
                      .rename(columns={"A1c PDL (Lab)": "hba1c", "Fasting GLU - PDL (Lab)": "fpg"}), on="sid", how="left")
    meta["is_eval_day"] = meta.day >= CONTEXT_DAYS
    meta.to_parquet(OUT / "cgmacros_windows.parquet", index=False)
    np.savez_compressed(OUT / "cgmacros_windows.npz", **arrs)

    persons = bio[bio.sid.isin(grid.sid.unique())][["sid", "group"]].reset_index(drop=True)
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    folds = {}
    for k, (_, te) in enumerate(sgkf.split(persons, persons.group, groups=persons.sid)):
        for s in persons.sid.iloc[te]:
            folds[s] = k
    (ROOT / "configs").mkdir(exist_ok=True)
    (ROOT / "configs/folds_cgmacros.json").write_text(json.dumps(folds, indent=1))
    fold_tab = persons.assign(fold=persons.sid.map(folds)).groupby(["fold", "group"]).size().unstack(fill_value=0)

    summary["cgmacros"] = dict(
        native_dexcom_readings=int(nat.dex_n.sum()), native_libre_readings=int(nat.lib_n.sum()),
        dexcom_blocks_resolved_pct=round(100 * nat.dex_resolved.sum() / nat.dex_blocks.sum(), 2),
        libre_blocks_resolved_pct=round(100 * nat.lib_resolved.sum() / nat.lib_blocks.sum(), 2),
        meals_raw=len(meals), meals_qc_energy_mismatch=int(meals.qc_energy_mismatch.sum()),
        meals_qc_extreme=int(meals.qc_extreme.sum()), meals_fiber_gt_carbs=int(meals.qc_fiber_gt_carbs.sum()),
        meals_merged=len(mm), merged_groups_with_2plus=int((mm.n_merged > 1).sum()),
        windows=len(meta), eligible=int(meta.eligible.sum()),
        excluded_future_meal_120=int(meta.future_meal_within_120.sum()), excluded_qc=int(meta.qc_bad.sum()),
        excluded_history=int((~(meta.obs_at_t0 & meta.hist_complete & (meta.hist_obs_frac >= MIN_HIST_OBS))).sum()),
        eligible_eval_days=int((meta.eligible & meta.is_eval_day).sum()),
        eligible_per_person_median=float(meta[meta.eligible].groupby("sid").size().median()),
        eligible_by_group=meta[meta.eligible].groupby("group").size().to_dict(),
        eligible_libre_t0=int((meta.eligible & meta.alt_obs_at_t0).sum()),
        folds=fold_tab.to_dict(),
    )
    # ---------------- BIG IDEAs
    bgrid, bmeals, demo = load_bigideas()
    bmeals = qc_meals(bmeals)
    # food-log items with identical start time are one eating event before the 30-min merge
    bm = pd.concat([merge_meals(g).assign(sid=s) for s, g in bmeals.groupby("sid")], ignore_index=True)
    bm.to_parquet(OUT / "bigideas_meals.parquet", index=False)
    bgrid.to_parquet(OUT / "bigideas_grid.parquet", index=False)
    bmeta, barrs = build_windows(bgrid, bm, "bigideas")
    bmeta = bmeta.merge(demo[["sid", "group", "Gender", "HbA1c"]].rename(columns={"HbA1c": "hba1c"}), on="sid", how="left")
    bmeta["is_eval_day"] = bmeta.day >= CONTEXT_DAYS
    bmeta.to_parquet(OUT / "bigideas_windows.parquet", index=False)
    np.savez_compressed(OUT / "bigideas_windows.npz", **barrs)
    summary["bigideas"] = dict(
        food_items=len(bmeals), meals_qc_energy_mismatch=int(bmeals.qc_energy_mismatch.sum()),
        meals_qc_extreme=int(bmeals.qc_extreme.sum()), meals_merged=len(bm), windows=len(bmeta),
        eligible=int(bmeta.eligible.sum()), excluded_future_meal_120=int(bmeta.future_meal_within_120.sum()),
        eligible_by_group=bmeta[bmeta.eligible].groupby("group").size().to_dict(),
        hr_missing_in_eligible_hist_pct=round(100 * float(np.isnan(barrs["hist_hr"][bmeta.eligible.to_numpy()]).mean()), 2),
    )
    (RES / "prep_summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
