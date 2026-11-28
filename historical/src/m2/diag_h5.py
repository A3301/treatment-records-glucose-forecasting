"""Paper 2, post hoc and descriptive (not in the frozen plan): why did insulin inputs not help (H5)?

Reads saved predictions and parameters only; no model is trained or changed.
  1. spread of the learned exogenous insulin sensitivity s_ext and secretion gain sigma (per-person medians);
  2. size of the modelled exogenous insulin drive s_ext * I_ext relative to glucose effectiveness p1;
  3. 60-min RMSE by tertile of the mean exogenous plasma insulin over [t0, t0+120] (insulin-treated windows).
Output: results/m2/h5_diagnostics.json, results/m2/h5_by_iext_tertile.csv
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_m2 as R  # noqa: E402

ROOT = R.ROOT
OUTP, RES = ROOT / "results/preds/m2", ROOT / "results/m2"
GRID0 = 144          # index of t0 on the -180 + 1.25 k grid


def main():
    w, exo, _, _ = R.load_m2()
    pr = pd.read_csv(OUTP / "full_params.csv", dtype={"sid": str, "person": str})
    ins = w.meta.person_insulin.astype(bool).to_numpy()
    med = pr.groupby("person")[["s_ext", "sigma", "p1"]].median()
    q = lambda x: [float(v) for v in np.percentile(x, [5, 50, 95])]  # noqa: E731
    drive = pr.s_ext.to_numpy()[ins] * exo[ins, GRID0:].mean(1)
    out = dict(s_ext_person_p5_p50_p95=q(med.s_ext), s_ext_bounds=[1e-5, 3e-3],
               sigma_person_p5_p50_p95=q(med.sigma), p1_window_p5_p50_p95=q(pr.p1[ins]),
               iext_t0_insulin_windows_p5_p50_p95=q(exo[ins, GRID0]),
               drive_sext_x_mean_iext_p5_p50_p95=q(drive),
               drive_over_p1_median=float(np.median(drive / pr.p1.to_numpy()[ins])))
    # 4. how variable are the doses? (fixed regimens make insulin a person-level constant)
    d = w.meta[ins]
    md = d[d.meal_dose_iu > 0]
    g = md.groupby("person").meal_dose_iu.agg(["mean", "std", "count"])
    g = g[g["count"] >= 2]
    from scipy.stats import spearmanr
    out.update(frac_windows_with_meal_dose=float((d.meal_dose_iu > 0).mean()),
               meal_dose_iu_median=float(md.meal_dose_iu.median()),
               spearman_meal_dose_vs_carbs=[float(v) for v in spearmanr(md.meal_dose_iu, md.carbs)],
               n_windows_meal_dose=len(md),
               within_person_cv_meal_dose_median=float((g["std"] / g["mean"]).median()), n_persons_cv=len(g))
    models = [m for m in ("full", "no_insulin", "neural_ode", "ridge", "xgb", "xgb_pk", "catboost", "lstm")
              if (OUTP / f"{m}.npz").exists()]
    P = {m: np.load(OUTP / f"{m}.npz")["pred"] for m in models}
    nat = {m: R.native(w, P[m], 60) for m in models}          # same 60-min native-reading rule as evaluate()
    ok_all = np.logical_and.reduce([nat[m][0] for m in models])
    sel = np.flatnonzero(ins & ok_all)
    tert = pd.qcut(exo[sel, GRID0:].mean(1), 3, labels=["low", "mid", "high"])
    rows = []
    for t in ("low", "mid", "high"):
        idx = sel[np.asarray(tert == t)]
        rows.append(dict(iext_tertile=t, n_windows=len(idx), n_persons=int(w.meta.person.iloc[idx].nunique()),
                         **{m: float(np.sqrt(np.mean((nat[m][1][idx] - nat[m][2][idx]) ** 2))) for m in models}))
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "h5_diagnostics.json").write_text(json.dumps(out, indent=1))
    T = pd.DataFrame(rows); T.to_csv(RES / "h5_by_iext_tertile.csv", index=False)
    print(json.dumps(out, indent=1)); print(T.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
