"""S4 (the analysis plan, additional analysis 10): ShanghaiT2DM -> window set in the CGMacros format.

Source: data/external/shanghai/raw (figshare 10.6084/m9.figshare.c.6310860, CC BY 4.0; not in VERI/).
Macronutrients: each food item ("name N g"; ml taken as g) is assigned by ordered regex rules
(configs/shanghai_food_rules.csv) to one FNDDS food (USDA FoodData Central survey foods 2024-10-31,
data/external/fndds); per-100 g values are read from FDC, never typed by hand.
A meal is macro-complete when every item has an amount, every item matched a rule and no item is
"data not available".

Glucose: FreeStyle Libre H every 15 min. Readings are written to the next 5-min grid point (as CGMacros Libre)
and stored in both `glucose` and `glucose_alt`, so that dataset.load('shanghai', sensor='libre') applies the
same alignment and eligibility rules as the CGMacros Libre windows used for training.

Outputs:
  data/processed/shanghai_windows.parquet / .npz, shanghai_meals.parquet
  results/s4/food_items.csv (every item with its rule, for audit), results/s4/prep_summary.json
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from meal_windows import MACROS, MERGE_MIN, STEP, build_windows, qc_meals, to_grid_ceil  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/external/shanghai/raw"
FNDDS = ROOT / "data/external/fndds/fndds_macros_per100g.csv"
RULES = ROOT / "configs/shanghai_food_rules.csv"
OUT = ROOT / "data/processed"
RES = ROOT / "results/s4"
ITEM_RE = re.compile(r"^(.*?)[\s,]*(\d+(?:\.\d+)?)\s*(g|ml)\s*$", re.I)
INSULIN_AGENTS = (r"insulin|gansulin|humulin|novolin|novorapid|lantus|glargine|detemir|degludec|aspart|lispro|"
                  r"levemir|toujeo|tresiba|humalog|glulisine|csii")


def fndds_table() -> pd.DataFrame:
    """Per-100 g macros of FNDDS foods (built from the FDC CSVs if missing)."""
    if not FNDDS.exists():
        raw = FNDDS.parent / "raw"
        nut = pd.read_csv(raw / "nutrient.csv")
        nb = nut.set_index("id").loc[[1003, 1004, 1005, 1008, 1079], "nutrient_nbr"].astype(float).astype(int)
        inv = {v: k for k, v in nb.items()}
        fn = pd.read_csv(raw / "food_nutrient.csv", usecols=["fdc_id", "nutrient_id", "amount"])
        fn = fn[fn.nutrient_id.isin(list(inv))].assign(nutrient_id=lambda d: d.nutrient_id.map(inv))
        W = fn.pivot_table(index="fdc_id", columns="nutrient_id", values="amount").rename(
            columns={1003: "protein", 1004: "fat", 1005: "carbs", 1008: "kcal", 1079: "fiber"})
        food = pd.read_csv(raw / "food.csv")
        food[["fdc_id", "description"]].merge(W, left_on="fdc_id", right_index=True).to_csv(FNDDS, index=False)
    return pd.read_csv(FNDDS).set_index("fdc_id")


def load_rules(T: pd.DataFrame):
    R = pd.read_csv(RULES, dtype={"fdc_id": str}).sort_values("order")
    rules = []
    for r in R.itertuples():
        if r.fdc_id in ("UNMAPPED", "ZERO"):
            per100 = None if r.fdc_id == "UNMAPPED" else dict(kcal=0.0, carbs=0.0, protein=0.0, fat=0.0, fiber=0.0)
            desc = r.fdc_id
        else:
            row = T.loc[int(r.fdc_id)]
            per100 = {c: float(row[c]) for c in MACROS}
            desc = row.description
        rules.append((r.category, re.compile(r.pattern), r.fdc_id, desc, per100))
    return rules


def classify(name: str, rules):
    for cat, pat, fid, desc, per100 in rules:
        if pat.search(name):
            return cat, fid, desc, per100
    return None, None, None, None


def parse_meal(text: str, rules, items_log: list, ctx: dict):
    """Returns macro dict (NaN if incomplete) and completeness flag."""
    tot = dict.fromkeys(MACROS, 0.0)
    complete = True
    for raw in [x.strip() for x in str(text).split("\n") if x.strip()]:
        m = ITEM_RE.match(raw)
        name = (m.group(1) if m else raw).strip().lower()
        grams = float(m.group(2)) if m else np.nan
        cat, fid, desc, per100 = classify(name, rules)
        ok = m is not None and per100 is not None
        items_log.append(dict(**ctx, item=raw, name=name, grams=grams, category=cat, fdc_id=fid, fndds=desc, used=ok))
        if not ok:
            complete = False
            continue
        for c in MACROS:
            tot[c] += per100[c] * grams / 100.0
    return tot, complete


def merge_complete(m: pd.DataFrame) -> pd.DataFrame:
    """meal_windows.merge_meals with the macro-completeness flag carried along (group complete = all complete)."""
    m = m.sort_values("t_meal").reset_index(drop=True)
    gid, first, g = [], None, -1
    for t in m.t_meal:
        if first is None or (t - first).total_seconds() / 60 > MERGE_MIN:
            g += 1
            first = t
        gid.append(g)
    m["grp"] = gid
    agg = {c: (lambda s: s.sum(min_count=1)) for c in MACROS}
    agg.update(t_meal="min", qc_bad="max", qc_fiber_gt_carbs="max", macro_complete="min", ins_rec="max")
    out = m.groupby("grp").agg(agg)
    out["n_merged"] = m.groupby("grp").size()
    return out.reset_index(drop=True)


def main(cohort: str = "t2dm"):
    """cohort: t2dm (the base hybrid S4 and treatment-aware) or t1dm (treatment-aware additional analysis 1, external transfer test)."""
    global RES
    C = cohort.upper()
    ds = "shanghai" if cohort == "t2dm" else "shanghai_t1dm"
    if cohort != "t2dm":
        RES = ROOT / "results/treatment/t1dm"
    T = fndds_table()
    rules = load_rules(T)
    S = pd.read_excel(RAW / f"Shanghai_{C}_Summary.xlsx")
    S["stem"] = S["Patient Number"].astype(str).str.strip()
    num = lambda s: pd.to_numeric(s, errors="coerce")  # noqa: E731
    clin = pd.DataFrame({
        "sid": S.stem, "person": S.stem.str.split("_").str[0],
        "Age": num(S["Age (years)"]), "BMI": num(S["BMI (kg/m2)"]),
        "Gender": S["Gender (Female=1, Male=2)"].map({1: "F", 2: "M"}),
        "hba1c": num(S["HbA1c (mmol/mol)"]) / 10.929 + 2.15,          # IFCC -> NGSP (%)
        "fpg": num(S["Fasting Plasma Glucose (mg/dl)"]),
        "fasting_insulin": num(S["Fasting Insulin (pmol/L)"]),
        "fasting_cpeptide": num(S["Fasting C-peptide (nmol/L)"]),
        "agents": S["Hypoglycemic Agents"].fillna("").astype(str),
    })
    clin["insulin_agent"] = clin.agents.str.lower().str.contains(INSULIN_AGENTS)

    grids, meals, items, file_ins = [], [], [], {}
    for f in sorted((RAW / f"Shanghai_{C}").glob("*.xls*")):
        sid = re.sub(r"\.xlsx?$", "", f.name)
        d = pd.read_excel(f)
        cols = {c: str(c).lower() for c in d.columns}
        tcol = next(c for c, l in cols.items() if l.startswith("date"))
        gcol = next(c for c, l in cols.items() if l.startswith("cgm"))
        dcol = next(c for c, l in cols.items() if l.startswith("dietary"))
        ins_cols = [c for c, l in cols.items() if ("insulin" in l and "non-insulin" not in l) or "csii" in l]
        d["t"] = pd.to_datetime(d[tcol], errors="coerce")
        d = d.dropna(subset=["t"]).sort_values("t")
        ins_rows = d[ins_cols].notna().any(axis=1) if ins_cols else pd.Series(False, index=d.index)
        file_ins[sid] = bool(ins_rows.any())
        ins_times = d.loc[ins_rows, "t"]
        g = d[["t", gcol]].dropna()
        t0g, t1g = g.t.min().ceil(f"{STEP}min"), g.t.max().ceil(f"{STEP}min")
        grid = pd.DataFrame(index=pd.date_range(t0g, t1g, freq=f"{STEP}min"))
        gl = pd.Series(pd.to_numeric(g[gcol], errors="coerce").values, index=to_grid_ceil(g.t)).groupby(level=0).last()
        grid["glucose"] = gl
        grid["glucose_alt"] = gl
        grid["hr"] = np.nan
        grid["act"] = np.nan
        grid = grid.rename_axis("t").reset_index()
        grid.insert(0, "sid", sid)
        grids.append(grid)
        for _, r in d[d[dcol].notna()].iterrows():
            tot, complete = parse_meal(r[dcol], rules, items, dict(sid=sid, t_meal=r.t))
            # insulin record within [t_meal - 4 h, t_meal + 2 h] (descriptive flag only)
            ins_rec = bool(((ins_times >= r.t - pd.Timedelta("240min")) & (ins_times <= r.t + pd.Timedelta("120min"))).any())
            meals.append(dict(sid=sid, t_meal=r.t, **{c: (tot[c] if complete else np.nan) for c in MACROS},
                              macro_complete=complete, ins_rec=ins_rec))
    grid = pd.concat(grids, ignore_index=True)
    meals = qc_meals(pd.DataFrame(meals))
    mm = pd.concat([merge_complete(g).assign(sid=s) for s, g in meals.groupby("sid")], ignore_index=True)
    meta, arrs = build_windows(grid, mm, ds)
    # build_windows enumerates each sid's merged meals in t_meal order -> meal_idx is the per-sid rank
    mm_idx = mm.copy()
    mm_idx["meal_idx"] = mm_idx.sort_values("t_meal").groupby("sid").cumcount()
    meta = meta.merge(mm_idx[["sid", "meal_idx", "macro_complete", "ins_rec"]], on=["sid", "meal_idx"], how="left")
    clin["file_insulin_record"] = clin.sid.map(file_ins).fillna(False)
    person_ins = clin.groupby("person").apply(lambda g: bool(g.insulin_agent.any() or g.file_insulin_record.any()))
    clin["person_insulin"] = clin.person.map(person_ins)
    meta = meta.merge(clin.drop(columns=["agents"]), on="sid", how="left")
    meta["group"] = "T2D" if cohort == "t2dm" else "T1D"
    OUT.mkdir(parents=True, exist_ok=True)
    RES.mkdir(parents=True, exist_ok=True)
    meta.to_parquet(OUT / f"{ds}_windows.parquet", index=False)
    np.savez_compressed(OUT / f"{ds}_windows.npz", **arrs)
    mm.to_parquet(OUT / f"{ds}_meals.parquet", index=False)
    I = pd.DataFrame(items)
    I.to_csv(RES / "food_items.csv", index=False)

    # eligibility as dataset.load(sensor='libre'), for the summary only
    sys.path.insert(0, str(ROOT / "src"))
    from dataset import load
    w = load(ds, sensor="libre")
    e = w.meta
    prim = e[~e.person_insulin.astype(bool) & e.macro_complete.astype(bool)]
    summ = dict(
        persons=int(clin.person.nunique()), files=len(clin), raw_meal_rows=len(meals), merged_meals=len(mm),
        items=len(I), items_with_amount=int(I.grams.notna().sum()), items_matched=int(I.category.notna().sum()),
        items_used=int(I.used.sum()), items_not_available=int((I.category == "not_available").sum()),
        items_unmatched=int((I.category.isna() & I.grams.notna()).sum()),
        meals_macro_complete=int(mm.macro_complete.sum()),
        persons_insulin=int(person_ins.sum()), persons_no_insulin=int((~person_ins).sum()),
        windows_all=len(meta), windows_eligible=len(e),
        eligible_S4_primary=len(prim), persons_S4_primary=int(prim.person.nunique()),
        eligible_S4_ins=int((e.person_insulin.astype(bool) & e.macro_complete.astype(bool)).sum()),
        persons_S4_ins=int(e[e.person_insulin.astype(bool) & e.macro_complete.astype(bool)].person.nunique()),
        eligible_S4_all=len(e), persons_S4_all=int(e.person.nunique()),
        carbs_median_primary=float(prim.carbs.median()), carbs_iqr_primary=[float(prim.carbs.quantile(.25)), float(prim.carbs.quantile(.75))],
        top_unmatched=I[I.category.isna()].name.value_counts().head(40).to_dict(),
        category_counts=I.category.value_counts().to_dict(),
    )
    (RES / "prep_summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in summ.items() if k not in ("top_unmatched", "category_counts")}, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "t2dm")
