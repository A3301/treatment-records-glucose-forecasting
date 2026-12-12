"""Supporting analyses for the manuscript (run after run_experiments.py and aggregate_results.py).

shap   : out-of-fold SHAP attributions of the selected model (CatBoost + treatment records). For each outer fold the
         model is refitted on the training persons with the fold's selected configuration (seed 0) and explained on
         the held-out persons only.
events : person-bootstrap contrasts of incident hyperglycaemia/hypoglycaemia detection between model pairs.
cohort : person-level clinical description of the analysed cohort by regimen.

Usage: python supporting_analyses.py {shap|events|cohort} --rev <deposit root> --repo <deposit root> [--threads 8]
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

BOOT, SEED = 5000, 2626
TARGET_60 = 11            # index of +60 min on the 5-min target grid (5, 10, ..., 120)


def setup(a):
    P, original, preds, seeds = A.load(a.rev, a.repo)
    w = P["w"]
    m = w.meta
    m["regimen"] = m.person.astype(str).map(A.regimen_by_person(P["data"])).fillna("none")
    base = (m.broad & m.has60).to_numpy(bool)
    ins = m.person_insulin.to_numpy(bool)
    return P, original, preds, w, m, base, ins


def task_shap(a):
    P, original, preds, w, m, base, ins = setup(a)
    import run_experiments as R
    from dataset import Standardizer
    from run_tabular import fill_targets
    from cv_models import fold_splits
    X = R.tab_matrix(P, original, "raw")
    g0 = w.hist_g[:, -1:]
    Yfill = fill_targets(np.nan_to_num(w.tgt_g - g0), w.tgt_mask)
    out = np.full((len(w), X.shape[1]), np.nan, np.float32)
    for k in range(5):
        info = json.loads(str(np.load(a.rev / "run/preds" / f"tab_cat_raw_f{k}.npz")["info"]))
        tr, te, _, _ = fold_splits(w, k, original, "broad")
        st = Standardizer().fit(X.iloc[tr])
        xtr, xte = st.transform(X.iloc[tr]), st.transform(X.iloc[te])
        model = R.make_model("cat", info["cfg"], 0, a.threads).fit(xtr, Yfill[tr])
        from catboost import Pool
        sv = model.get_feature_importance(Pool(xte), type="ShapValues")   # (n, targets, features + 1)
        out[te] = sv[:, TARGET_60, :-1]
        print("shap fold", k, sv.shape, flush=True)
    cols = list(X.columns)
    np.savez_compressed(a.rev / "results/shap_cat_raw_60.npz", shap=out, columns=np.array(cols))
    treat = [c for c in cols if c in original.INS_COLS]
    sel = base & ins
    rows = []
    for sub, mask in (("insulin", sel), ("csii", sel & m.regimen.eq("csii").to_numpy()),
                      ("sc", sel & m.regimen.eq("sc").to_numpy()), ("no_insulin", base & ~ins)):
        S = np.abs(out[mask])
        tot = S.sum(1)
        share = S[:, [cols.index(c) for c in treat]].sum(1) / tot
        r = dict(subset=sub, windows=int(mask.sum()), treatment_share_mean=float(share.mean()),
                 treatment_share_median=float(np.median(share)))
        for c in cols:
            r[c] = float(S[:, cols.index(c)].mean())
        rows.append(r)
    pd.DataFrame(rows).to_csv(a.rev / "results/shap_summary_60.csv", index=False)
    print(pd.DataFrame(rows)[["subset", "windows", "treatment_share_mean"]].round(3).to_string(index=False))


def event_flags(w, Pm, rows_, thr, below):
    M = w.tgt_mask & rows_[:, None]
    Y = np.where(M, w.tgt_g, np.nan)
    Pp = np.where(M, Pm, np.nan)
    with np.errstate(all="ignore"):
        te = (np.nanmin(Y, 1) < thr) if below else (np.nanmax(Y, 1) > thr)
        pe = (np.nanmin(Pp, 1) < thr) if below else (np.nanmax(Pp, 1) > thr)
    return te & rows_, pe & rows_


def task_events(a):
    P, original, preds, w, m, base, ins = setup(a)
    person = m.person.astype(str).to_numpy()
    day = np.floor(m.day.to_numpy(float)).astype(int)
    g0 = w.hist_g[:, -1]
    pairs = [("tab_cat_raw", "tab_cat_base"), ("tab_xgb_raw", "tab_xgb_base"), ("tab_cat_raw", "tab_ridge_base"),
             ("tab_cat_raw", "tab_xgb_base"), ("tab_cat_raw", "hyb_A4"), ("tab_cat_raw", "hyb_A0")]
    out = []
    for sub, mask in (("insulin", base & ins), ("csii", base & ins & m.regimen.eq("csii").to_numpy()),
                      ("sc", base & ins & m.regimen.eq("sc").to_numpy())):
        for name, thr, below in (("incident hyper >180", 180.0, False), ("incident hypo <70", 70.0, True)):
            rows_ = mask & ((g0 >= thr) if below else (g0 <= thr)) & np.isfinite(g0)
            people, pix = np.unique(person[rows_], return_inverse=True)
            pdays = pd.Series(list(zip(m.sid[rows_], day[rows_]))).groupby(pix).nunique().to_numpy()
            draw = np.random.default_rng(SEED).integers(len(people), size=(BOOT, len(people)))
            stats = {}
            for key in {p for pr in pairs for p in pr}:
                te, pe = event_flags(w, preds[key], rows_, thr, below)
                te, pe = te[rows_], pe[rows_]
                ev = np.bincount(pix, te, len(people))
                tp = np.bincount(pix, te & pe, len(people))
                fa = np.bincount(pix, pe & ~te, len(people))
                stats[key] = (ev, tp, fa)
            for a_, b_ in pairs:
                ev, tpa, faa = stats[a_]
                _, tpb, fab = stats[b_]
                if ev.sum() == 0:
                    continue
                with np.errstate(all="ignore"):
                    sd = (tpa[draw].sum(1) - tpb[draw].sum(1)) / ev[draw].sum(1)
                fd = (faa[draw].sum(1) - fab[draw].sum(1)) / pdays[draw].sum(1)
                out.append(dict(subset=sub, event=name, added=a_, reference=b_, windows=int(rows_.sum()),
                                people=len(people), events=int(ev.sum()),
                                sens_added=tpa.sum() / ev.sum(), sens_reference=tpb.sum() / ev.sum(),
                                sens_diff=(tpa.sum() - tpb.sum()) / ev.sum(),
                                sens_lo95=float(np.nanquantile(sd, .025)), sens_hi95=float(np.nanquantile(sd, .975)),
                                fa_pd_added=faa.sum() / pdays.sum(), fa_pd_reference=fab.sum() / pdays.sum(),
                                fa_pd_diff=(faa.sum() - fab.sum()) / pdays.sum(),
                                fa_lo95=float(np.quantile(fd, .025)), fa_hi95=float(np.quantile(fd, .975)),
                                person_days=int(pdays.sum())))
    D = pd.DataFrame(out)
    D.to_csv(a.rev / "results/event_contrasts.csv", index=False)
    pd.set_option("display.width", 250)
    print(D.round(3).to_string(index=False))


def task_cohort(a):
    P, original, preds, w, m, base, ins = setup(a)
    data = P["data"]
    sel = base
    M = m.loc[sel].copy()
    M["person"] = M.person.astype(str)
    per = M.groupby("person").agg(windows=("person", "size"), regimen=("regimen", "first"),
                                  insulin=("person_insulin", "first"))
    cols = [c for c in ("age", "sex", "bmi", "duration", "hba1c", "fasting_cpeptide") if c in m.columns]
    for c in cols:
        per[c] = M.groupby("person")[c].first()
    per["meal_dose_share"] = M.groupby("person").meal_dose_visible.mean()
    per.to_csv(a.rev / "results/cohort_people.csv")
    def q(s):
        s = pd.to_numeric(s, errors="coerce").dropna()
        return f"{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})" if len(s) else ""
    rows = []
    for name, g in (("insulin", per[per.insulin]), ("csii", per[per.insulin & per.regimen.eq("csii")]),
                    ("sc", per[per.insulin & per.regimen.eq("sc")]), ("no_insulin", per[~per.insulin])):
        r = dict(group=name, people=len(g), windows=int(g.windows.sum()), windows_per_person=q(g.windows),
                 meal_dose_share=q(100 * g.meal_dose_share))
        for c in cols:
            r[c] = q(g[c]) if c != "sex" else str(g[c].value_counts().to_dict())
        rows.append(r)
    D = pd.DataFrame(rows)
    D.to_csv(a.rev / "results/cohort_table.csv", index=False)
    print("columns available:", cols)
    print(D.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["shap", "events", "cohort"])
    ap.add_argument("--rev", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    {"shap": task_shap, "events": task_events, "cohort": task_cohort}[a.task](a)


if __name__ == "__main__":
    main()
