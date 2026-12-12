"""Builds every number, table source and per-person file used by the manuscript and supplement.

Reads run/preds (held-out predictions) and results/*.csv written by aggregate_results.py and supporting_analyses.py, and writes:
  results/cohort_table.csv          clinical description by regimen (person level)
  results/person_rmse_60.csv        per-person 60-min RMSE of every model (insulin-treated persons)
  results/proposed_vs_comparators.csv  proposed model versus every comparator, all horizons, with Holm-adjusted P
  results/paper_numbers.json        scalar numbers quoted in the text

Usage: python build_numbers.py --rev <deposit root> --repo <deposit root>
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import aggregate_results as A  # noqa: E402

PROPOSED = "tab_cat_raw"
COMPARATORS = ["tab_cat_base", "tab_xgb_raw", "tab_xgb_pk", "tab_xgb_act", "tab_xgb_base", "tab_ridge_raw",
               "tab_ridge_base", "hyb_A4", "hyb_A0", "persist", "linear"]
HORIZONS = (30, 60, 90, 120)


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(running, 1.0)
    return adj


def q(s, d=1):
    s = pd.to_numeric(s, errors="coerce").dropna()
    return f"{s.median():.{d}f} ({s.quantile(.25):.{d}f}–{s.quantile(.75):.{d}f})" if len(s) else ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    a = ap.parse_args()
    res = a.rev / "results"
    P, original, preds, seeds = A.load(a.rev, a.repo)
    w = P["w"]
    m = w.meta
    m["regimen"] = m.person.astype(str).map(A.regimen_by_person(P["data"])).fillna("none")
    person = m.person.astype(str).to_numpy()
    base = (m.broad & m.has60).to_numpy(bool)
    ins = m.person_insulin.to_numpy(bool)
    subsets = {"insulin": base & ins, "csii": base & ins & m.regimen.eq("csii").to_numpy(),
               "sc": base & ins & m.regimen.eq("sc").to_numpy(), "no_insulin": base & ~ins}

    # ---------------------------------------------------------------- cohort table (person level)
    M = m.loc[base].copy()
    M["person"] = M.person.astype(str)
    g = M.groupby("person")
    per = pd.DataFrame(dict(windows=g.size(), regimen=g.regimen.first(), insulin=g.person_insulin.first(),
                            age=g.Age.first(), male=g.sex_m.first(), bmi=g.BMI.first(), duration=g.duration.first(),
                            hba1c=g.hba1c.first(), fpg=g.fpg.first(), cpep=g.fasting_cpeptide.first(),
                            meal_dose=g.meal_dose_visible.mean(), carbs=g.carbs.median()))
    rows = []
    groups = (("Insulin-treated, all", per[per.insulin]), ("CSII", per[per.insulin & per.regimen.eq("csii")]),
              ("Multiple daily injections", per[per.insulin & per.regimen.eq("sc")]),
              ("No insulin", per[~per.insulin]))
    for name, gg in groups:
        rows.append({"Group": name, "People": len(gg), "Windows": int(gg.windows.sum()),
                     "Windows per person": q(gg.windows, 0), "Age, years": q(gg.age),
                     "Male, n (%)": f"{int(gg.male.sum())} ({100 * gg.male.mean():.0f})",
                     "BMI, kg/m2": q(gg.bmi), "Diabetes duration, years": q(gg.duration),
                     "HbA1c, %": q(gg.hba1c), "Fasting plasma glucose, mg/dL": q(gg.fpg),
                     "Fasting C-peptide, nmol/L": q(gg.cpep, 2),
                     "Meal carbohydrate, g": q(gg.carbs, 0),
                     "Windows with a recorded meal-time dose, %": q(100 * gg.meal_dose, 0)})
    C = pd.DataFrame(rows)
    C.to_csv(res / "cohort_table.csv", index=False)
    print(C.T.to_string())

    # ---------------------------------------------------------------- per-person 60-min RMSE
    sel = subsets["insulin"]
    cols = {}
    for key in [PROPOSED] + COMPARATORS:
        ok, e2, _ = A.errors_at(w, preds[key], 60, original)
        t = sel & ok
        cols[key] = pd.Series(e2[t]).groupby(person[t]).mean() ** .5
    PR = pd.DataFrame(cols)
    PR["regimen"] = per.regimen.reindex(PR.index)
    PR["windows"] = per.windows.reindex(PR.index)
    PR.to_csv(res / "person_rmse_60.csv")

    # ---------------------------------------------------------------- proposed versus comparators
    out = []
    for h in HORIZONS:
        okp, ep, _ = A.errors_at(w, preds[PROPOSED], h, original)
        for key in COMPARATORS:
            okc, ec, _ = A.errors_at(w, preds[key], h, original)
            for sub, mask in subsets.items():
                if h != 60 and sub != "insulin":
                    continue
                take = mask & okp & okc
                r = A.contrast(person, take, ep, ec)
                out.append(dict(comparator=key, label=A.LABEL.get(key, key), horizon=h, subset=sub, **r))
    D = pd.DataFrame(out)
    D["wilcoxon_p_holm"] = np.nan
    for (h, sub), idx in D.groupby(["horizon", "subset"]).groups.items():
        D.loc[idx, "wilcoxon_p_holm"] = holm(D.loc[idx, "wilcoxon_p"].to_numpy())
    D.to_csv(res / "proposed_vs_comparators.csv", index=False)
    pd.set_option("display.width", 250)
    show = D[(D.horizon == 60) & (D.subset == "insulin")]
    print(show[["comparator", "rmse_added", "rmse_reference", "delta", "lo95", "hi95", "person_mean_delta",
                "person_lo95", "person_hi95", "people_lower_error", "wilcoxon_p", "wilcoxon_p_holm"]].round(3)
          .to_string(index=False))

    # ---------------------------------------------------------------- scalar numbers
    acc = pd.read_csv(res / "accuracy.csv")
    con = pd.read_csv(res / "contrasts.csv")
    cohort = json.loads((res / "cohort.json").read_text())
    N = dict(cohort=cohort, people_insulin=int(len(per[per.insulin])), windows_insulin=int(sel.sum()),
             people_total=int(len(per)), windows_total=int(base.sum()))
    N["accuracy_60"] = acc[(acc.horizon == 60)].set_index(["model", "subset"])[["rmse", "lo95", "hi95", "mae",
                                                                                 "seed_mean", "seed_sd"]] \
        .reset_index().to_dict("records")
    N["treatment_effect_60"] = con[(con.horizon == 60) & con.contrast.isin(
        ["treatment summaries", "total: treatment package"])].to_dict("records")
    (res / "paper_numbers.json").write_text(json.dumps(N, indent=1, default=float))


if __name__ == "__main__":
    main()
