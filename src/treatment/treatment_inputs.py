"""insulin / drug inputs for the ShanghaiT2DM Libre windows, exclusions and person-level folds.

Windows: dataset.load('shanghai', sensor='libre') (same alignment/eligibility as the base hybrid S4).
Additional exclusions (the analysis plan §3):
  excl_iv           i.v. insulin in [t0 - 6 h, t0 + 120 min]
  excl_future_dose  s.c. or CSII bolus dose in (t0 + 15, t0 + 120]
Inputs (only records with timestamp <= t0 + 15 min; pump basal: last rate <= t0):
  exo     [N, 241] exogenous plasma insulin (mU/L) at t = -180 + 1.25 k min (insulin_pk.exo_concentration)
  agi     [N, 4]   alpha-glucosidase inhibitor within [t_meal - 30, t_meal + 15] for the (<= 4) meals in
                   (t0 - 180, t0], aligned with physiology.meal_events
  tabular insulin features (DataFrame) and drug-class indicators (records in (t0 - 24 h, t0 + 15])
Folds: StratifiedGroupKFold(5, shuffle, seed 0) over persons; strata = regimen (csii > sc > none).

Outputs: data/processed/m2_inputs.npz, data/processed/m2_features.parquet, configs/folds_shanghai.json,
         results/treatment/prep_summary.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from dataset import ROOT, load  # noqa: E402
import insulin_pk as PK  # noqa: E402

EVENTS = ROOT / "data/processed/shanghai_insulin_events.parquet"
SUMMARY = ROOT / "data/external/shanghai/raw/Shanghai_T2DM_Summary.xlsx"
OUT_NPZ = ROOT / "data/processed/m2_inputs.npz"
OUT_FEAT = ROOT / "data/processed/m2_features.parquet"
FOLDS = ROOT / "configs/folds_shanghai.json"
RES = ROOT / "results/treatment"
GRID = -180.0 + 1.25 * np.arange(241)
DRUGS = ["agi", "biguanide", "sulfonylurea", "glinide", "dpp4", "sglt2", "glp1ra", "tzd"]
COMP = ["rapid", "regular", "nph"]
LOOK = pd.Timedelta("24h")


def clinical(summary=None):
    S = pd.read_excel(summary or SUMMARY)
    sid = S["Patient Number"].astype(str).str.strip()
    num = lambda c: pd.to_numeric(S[c], errors="coerce")  # noqa: E731
    dur = next(c for c in S.columns if str(c).lower().startswith("duration of diabetes"))
    return pd.DataFrame({"sid": sid, "weight": num("Weight (kg)"), "duration": num(dur),
                         "tg": num("Triglyceride (mmol/L)"), "cpep2h": num("2-hour Postprandial C-peptide (nmol/L)"),
                         "hypo_hist": S["Hypoglycemia (yes/no)"].astype(str).str.lower().str.startswith("y")}
                        ).set_index("sid")


def window_inputs(meta, E, clin, pk, taus, ds="shanghai"):
    by = {s: g.sort_values("t") for s, g in E.groupby("sid")}     # every file has a record_start row
    meals = pd.read_parquet(ROOT / f"data/processed/{ds}_meals.parquet")
    mby = {s: g.sort_values("t_meal") for s, g in meals.groupby("sid")}
    first_t = {s: g[g.kind == "record_start"].t.min() for s, g in by.items()}
    N = len(meta)
    exo = np.zeros((N, len(GRID)), np.float32)
    agi = np.zeros((N, 4), np.float32)
    rows = []
    for i, (sid, t0) in enumerate(zip(meta.sid, meta.t0)):
        g = by.get(sid, pd.DataFrame(columns=E.columns))
        bw = float(clin.weight.get(sid, np.nan))
        bw = bw if np.isfinite(bw) and bw > 0 else 65.0
        dt = (g.t - t0).dt.total_seconds() / 60 if len(g) else pd.Series(dtype=float)
        bol = g[g.kind.isin(["sc", "csii_bolus"])]
        dtb = dt[bol.index] if len(g) else dt
        # exclusions
        iv = g[(g.kind == "iv")]
        excl_iv = bool(((iv.t >= t0 - pd.Timedelta("6h")) & (iv.t <= t0 + pd.Timedelta("120min"))).any())
        excl_fd = bool(((dtb > 15) & (dtb <= 120)).any())
        # bolus doses within the past 24 h up to t0+15 (long-acting handled as steady state)
        use = bol[(dtb > -LOOK.total_seconds() / 60) & (dtb <= 15)]
        nonlong = use[use.cls != "insulin_long"]
        doses = [(float(o), float(r.iu), r.rapid_frac, r.regular_frac, r.nph_frac)
                 for o, r in zip(dt[nonlong.index], nonlong.itertuples())]
        long_daily = float(use[use.cls == "insulin_long"].iu.sum())
        bas = g[(g.kind == "csii_basal") & (g.t <= t0) & (g.t > t0 - LOOK)]
        pump = float(bas.rate_iu_h.iloc[-1]) if len(bas) else 0.0
        basal = long_daily / 1440.0 + pump / 60.0
        exo[i] = PK.exo_concentration(GRID, doses, basal, bw, pk, taus)
        # drugs: classes recorded in (t0-24h, t0+15]
        dr = g[(g.kind == "drug") & (dt > -LOOK.total_seconds() / 60) & (dt <= 15)] if len(g) else g
        # AGI per meal (meal_events order: meals in (t0-180, t0], last 4, ascending)
        mg = mby.get(sid)
        if mg is not None:
            sel = mg[(mg.t_meal > t0 - pd.Timedelta("180min")) & (mg.t_meal <= t0)].tail(4)
            agt = g[(g.kind == "drug") & (g.cls == "agi")].t if len(g) else pd.Series(dtype="datetime64[ns]")
            for j, tm in enumerate(sel.t_meal):
                agi[i, j] = float(((agt >= tm - pd.Timedelta("30min")) & (agt <= tm + pd.Timedelta("15min"))).any())
        feat = dict(excl_iv=excl_iv, excl_future_dose=excl_fd,
                    lookback_incomplete=bool(first_t[sid] > t0 - LOOK),
                    long_daily_iu=long_daily, pump_rate_iuh=pump, exo_t0=float(exo[i, 144]),
                    min_since_bolus=float(min(24 * 60, -dtb[dtb <= 15].max())) if (dtb <= 15).any() else 24 * 60.0)
        meal_d = use[(dtb[use.index] >= -30) & (dtb[use.index] <= 15)] if len(use) else use
        feat["meal_dose_iu"] = float(meal_d[meal_d.cls != "insulin_long"].iu.sum()) if len(meal_d) else 0.0
        for c in COMP:
            fr = f"{c}_frac"
            for h in (1, 3, 6):
                sel_h = nonlong[(dt[nonlong.index] > -60 * h)] if len(nonlong) else nonlong
                feat[f"{c}_iu_{h}h"] = float((sel_h.iu * sel_h[fr]).sum()) if len(sel_h) else 0.0
        for d in DRUGS:
            feat[f"drug_{d}"] = float((dr.cls == d).any()) if len(dr) else 0.0
        feat["agi_now"] = float(agi[i, len(sel) - 1]) if mg is not None and len(sel) else 0.0
        rows.append(feat)
    return exo, agi, pd.DataFrame(rows)


def regimen(E):
    k = E.groupby(E.sid.str.split("_").str[0]).kind.agg(set)
    return k.map(lambda s: "csii" if {"csii_bolus", "csii_basal"} & s else ("sc" if "sc" in s else "none"))


def make_folds(persons, reg, seed=0):
    from sklearn.model_selection import StratifiedGroupKFold
    p = np.array(sorted(persons))
    y = np.array([reg.get(x, "none") for x in p])
    f = {}
    for k, (_, te) in enumerate(StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(p, y, groups=p)):
        for x in p[te]:
            f[str(x)] = k
    return f


def main(cohort="t2dm"):
    """cohort t1dm: treatment-aware additional analysis 1 (external transfer test): *_t1dm inputs, no folds."""
    t1 = cohort == "t1dm"
    ds = "shanghai_t1dm" if t1 else "shanghai"
    pk = PK.load_pk()
    taus = PK.class_taus(pk)
    E = pd.read_parquet(ROOT / "data/processed/shanghai_t1dm_insulin_events.parquet" if t1 else EVENTS)
    clin = clinical(SUMMARY.parent / "Shanghai_T1DM_Summary.xlsx" if t1 else None)
    w = load(ds, sensor="libre")
    meta = w.meta
    exo, agi, F = window_inputs(meta, E, clin, pk, taus, ds=ds)
    if t1:
        F.insert(0, "sid", meta.sid.values); F.insert(1, "meal_idx", meta.meal_idx.values)
        F.insert(2, "person", meta.person.astype(str).values)
        F["duration"] = meta.sid.map(clin.duration).values
        F["weight"] = meta.sid.map(clin.weight).values
        F["regimen"] = F.person.map(regimen(E)).fillna("none").values
        F["person_insulin"] = meta.person_insulin.astype(bool).values
        F["macro_complete"] = meta.macro_complete.astype(bool).values
        F["m2_eligible"] = F.macro_complete & ~F.excl_iv & ~F.excl_future_dose
        np.savez_compressed(ROOT / "data/processed/m2_t1dm_inputs.npz", exo=exo, agi=agi,
                            sid=meta.sid.to_numpy().astype(str), meal_idx=meta.meal_idx.to_numpy(), grid=GRID)
        F.to_parquet(ROOT / "data/processed/m2_t1dm_features.parquet", index=False)
        e = F[F.m2_eligible]
        summ = dict(windows_libre_eligible=len(F), excl_iv=int(F.excl_iv.sum()), excl_future_dose=int(F.excl_future_dose.sum()),
                    macro_incomplete=int((~F.macro_complete).sum()), m2_eligible=len(e), persons=int(e.person.nunique()),
                    regimen_persons=pd.Series(regimen(E)).value_counts().to_dict(),
                    windows_with_meal_dose=int((e.meal_dose_iu > 0).sum()))
        (RES / "t1dm").mkdir(parents=True, exist_ok=True)
        (RES / "t1dm/prep_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
        print(json.dumps(summ, indent=1, default=str))
        return
    F.insert(0, "sid", meta.sid.values); F.insert(1, "meal_idx", meta.meal_idx.values)
    F.insert(2, "person", meta.person.astype(str).values)
    F["duration"] = meta.sid.map(clin.duration).values
    F["weight"] = meta.sid.map(clin.weight).values
    reg = regimen(E)
    F["regimen"] = F.person.map(reg).fillna("none").values
    F["person_insulin"] = meta.person_insulin.astype(bool).values
    F["macro_complete"] = meta.macro_complete.astype(bool).values
    F["m2_eligible"] = F.macro_complete & ~F.excl_iv & ~F.excl_future_dose
    np.savez_compressed(OUT_NPZ, exo=exo, agi=agi, sid=meta.sid.to_numpy().astype(str), meal_idx=meta.meal_idx.to_numpy(),
                        grid=GRID, taus=np.array([taus[c] for c in COMP]))
    F.to_parquet(OUT_FEAT, index=False)
    persons = sorted(meta.person.astype(str).unique())
    folds = make_folds(persons, reg.to_dict())
    FOLDS.write_text(json.dumps(folds, indent=0))
    e = F[F.m2_eligible]
    summ = dict(windows_libre_eligible=len(F), excl_iv=int(F.excl_iv.sum()), excl_future_dose=int(F.excl_future_dose.sum()),
                macro_incomplete=int((~F.macro_complete).sum()), m2_eligible=len(e),
                m2_eligible_insulin=int(e.person_insulin.sum()), persons_insulin=int(e[e.person_insulin].person.nunique()),
                m2_eligible_no_insulin=int((~e.person_insulin).sum()), persons_no_insulin=int(e[~e.person_insulin].person.nunique()),
                regimen_persons=pd.Series(reg).value_counts().to_dict(),
                lookback_incomplete=int(e.lookback_incomplete.sum()),
                windows_with_meal_dose=int((e.meal_dose_iu > 0).sum()), windows_agi_now=int(e.agi_now.sum()),
                taus_min={c: round(taus[c], 1) for c in COMP},
                folds_persons={k: int(sum(v == k for v in folds.values())) for k in range(5)})
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "prep_summary.json").write_text(json.dumps(summ, indent=1, default=str), encoding="utf-8")
    print(json.dumps(summ, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t2dm")
