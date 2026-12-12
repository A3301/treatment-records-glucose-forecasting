"""Aggregate-level results of the study. Writes CSV/JSON to <root>/results."""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import strict_cohort as F  # noqa: E402

BOOT, SEED = 5000, 2626
MARGIN = 2.0
HORIZONS = (30, 60, 90, 120)
HYB_ARMS = ("A0", "A1", "A2", "A3", "A4", "pk067", "pk150")
TAB = {"ridge": ("base", "raw", "pk", "act"), "xgb": ("base", "raw", "pk", "act"), "cat": ("base", "raw")}
LABEL = {"hyb_A0": "Hybrid A0, no treatment inputs", "hyb_A1": "Hybrid A1, + treatment summaries",
         "hyb_A2": "Hybrid A2, + AGI factor", "hyb_A3": "Hybrid A3, + insulin curve input",
         "hyb_A4": "Hybrid A4, + insulin-action term (full)", "hyb_pk067": "Hybrid A4, t_max x0.67",
         "hyb_pk150": "Hybrid A4, t_max x1.5", "persist": "Persistence", "linear": "Linear extrapolation"}
for lr, name in (("ridge", "Ridge"), ("xgb", "XGBoost"), ("cat", "CatBoost")):
    for arm, txt in (("base", "no treatment inputs"), ("raw", "+ treatment summaries"),
                     ("pk", "+ treatment summaries + PK plasma insulin"),
                     ("act", "+ treatment summaries + insulin action")):
        LABEL[f"tab_{lr}_{arm}"] = f"{name}, {txt}"
    for arm, txt in (("stack_A4", "+ treatment summaries + treatment-aware hybrid trajectory"),
                     ("stack_A0raw", "+ treatment summaries + no-treatment hybrid trajectory"),
                     ("stack_A0", "no treatment inputs + no-treatment hybrid trajectory")):
        LABEL[f"tab_{lr}_{arm}"] = f"{name}, {txt}"


def load(rev, repo):
    scratch = rev / "run/data/processed"
    F.setup(repo, scratch)
    import run_treatment_hybrid as original
    P = joblib.load(scratch / "prepared.joblib")
    w = P["w"]
    n = len(w)
    preds, seeds = {}, {}
    for f in sorted((rev / "run/preds").glob("*.npz")):
        stem = f.stem.rsplit("_f", 1)[0]
        z = np.load(f)
        if stem not in preds:
            preds[stem] = np.full((n, 24), np.nan, np.float32)
            seeds[stem] = np.full((z["pred"].shape[0], n, 24), np.nan, np.float32)
        te = z["te"]
        assert np.isnan(preds[stem][te]).all()
        seeds[stem][:, te] = z["pred"]
        preds[stem][te] = z["pred"].mean(0)
    for k in list(preds):
        nfold = len(list((rev / "run/preds").glob(f"{k}_f*.npz")))
        if nfold < 5:
            print("incomplete, dropped:", k, nfold)
            del preds[k], seeds[k]
    from run_tabular import linear_extrap
    preds["persist"] = np.repeat(w.hist_g[:, -1:], 24, axis=1).astype(np.float32)
    preds["linear"] = linear_extrap(w).astype(np.float32)
    return P, original, preds, seeds


def regimen_by_person(data):
    E = pd.concat([g.assign(sid=s) for s, g in data.event_groups.items()])
    k = E.groupby(E.sid.str.split("_").str[0]).kind.agg(set)
    return k.map(lambda s: "csii" if {"csii_bolus", "csii_basal"} & s else ("sc" if "sc" in s else "none"))


def errors_at(w, P, h, original):
    ok, p, y = original.horizon_errors(w, P, h)
    return ok, (p - y) ** 2, np.abs(p - y)


def person_sums(person, take, e):
    people, ix = np.unique(person[take], return_inverse=True)
    return people, np.bincount(ix), np.bincount(ix, weights=e[take])


def boot_rmse(person, take, e):
    _, n, s = person_sums(person, take, e)
    draw = np.random.default_rng(SEED).integers(len(n), size=(BOOT, len(n)))
    r = np.sqrt(s[draw].sum(1) / n[draw].sum(1))
    return np.quantile(r, [.025, .975])


def contrast(person, take, ea, eb):
    people, n, sa = person_sums(person, take, ea)
    _, _, sb = person_sums(person, take, eb)
    draw = np.random.default_rng(SEED).integers(len(n), size=(BOOT, len(n)))
    nc = n[draw].sum(1)
    d = np.sqrt(sa[draw].sum(1) / nc) - np.sqrt(sb[draw].sum(1) / nc)
    pa, pb = np.sqrt(sa / n), np.sqrt(sb / n)
    pdiff = pa - pb
    pm = pdiff[draw].mean(1)
    delta = float(np.sqrt(ea[take].mean()) - np.sqrt(eb[take].mean()))
    lo95, hi95 = np.quantile(d, [.025, .975])
    lo90, hi90 = np.quantile(d, [.05, .95])
    try:
        p = float(wilcoxon(pa, pb).pvalue)
    except ValueError:
        p = np.nan
    if lo90 > -MARGIN and hi90 < MARGIN:
        verdict = "equivalent"
    elif lo95 > 0 or hi95 < 0:
        verdict = "different"
    else:
        verdict = "inconclusive"
    return dict(windows=int(take.sum()), people=len(n), rmse_added=float(np.sqrt(ea[take].mean())),
                rmse_reference=float(np.sqrt(eb[take].mean())), delta=delta, lo95=lo95, hi95=hi95, lo90=lo90,
                hi90=hi90, smallest_equiv_margin=float(max(abs(lo90), abs(hi90))), verdict=verdict,
                person_mean_delta=float(pdiff.mean()), person_lo95=float(np.quantile(pm, .025)),
                person_hi95=float(np.quantile(pm, .975)), median_person_delta=float(np.median(pdiff)),
                people_lower_error=int((pdiff < 0).sum()), wilcoxon_p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    a = ap.parse_args()
    out = a.rev / "results"
    out.mkdir(exist_ok=True)
    P, original, preds, seeds = load(a.rev, a.repo)
    w, data, strict = P["w"], P["data"], P["strict"]
    m = w.meta
    person = m.person.astype(str).to_numpy()
    reg = regimen_by_person(data)
    m["regimen"] = m.person.astype(str).map(reg).fillna("none")
    base = (m.broad & m.has60).to_numpy(bool)
    ins = m.person_insulin.to_numpy(bool)
    subsets = {
        "insulin": base & ins,
        "no_insulin": base & ~ins,
        "insulin_csii": base & ins & m.regimen.eq("csii").to_numpy(),
        "insulin_sc": base & ins & m.regimen.eq("sc").to_numpy(),
        "insulin_meal_dose": base & ins & m.meal_dose_visible.to_numpy(bool),
        "insulin_no_meal_dose": base & ins & ~m.meal_dose_visible.to_numpy(bool),
        "insulin_24h_complete": base & ins & m.lookback_complete.to_numpy(bool),
        "insulin_frozen_overlap": base & ins & m.legacy_common.to_numpy(bool),
        "insulin_intervening_event": base & ins & m.intervening_event.to_numpy(bool),
    }
    # ------------------------------------------------------------------ accuracy table
    rows = []
    for key, Pm in preds.items():
        for h in HORIZONS:
            ok, e2, ea = errors_at(w, Pm, h, original)
            for sub in ("insulin", "no_insulin", "insulin_csii", "insulin_sc", "insulin_meal_dose",
                        "insulin_no_meal_dose"):
                take = subsets[sub] & ok
                if not take.any():
                    continue
                lo, hi = boot_rmse(person, take, e2)
                r = dict(model=key, label=LABEL.get(key, key), subset=sub, horizon=h, windows=int(take.sum()),
                         people=len(set(person[take])), rmse=float(np.sqrt(e2[take].mean())), lo95=lo, hi95=hi,
                         mae=float(ea[take].mean()))
                if key in seeds and seeds[key].shape[0] > 1:
                    sr = [float(np.sqrt(errors_at(w, s, h, original)[1][take].mean())) for s in seeds[key]]
                    r.update(seed_rmse=json.dumps([round(x, 3) for x in sr]), seed_mean=float(np.mean(sr)),
                             seed_sd=float(np.std(sr, ddof=1)))
                rows.append(r)
    R = pd.DataFrame(rows)
    R.to_csv(out / "accuracy.csv", index=False)
    # ------------------------------------------------------------------ contrasts
    pairs = [("hyb_A1", "hyb_A0", "step: treatment summaries"), ("hyb_A2", "hyb_A1", "step: AGI factor"),
             ("hyb_A3", "hyb_A2", "step: insulin curve input"), ("hyb_A4", "hyb_A3", "step: insulin-action term"),
             ("hyb_A4", "hyb_A0", "total: treatment package"), ("hyb_pk067", "hyb_A4", "PK t_max x0.67"),
             ("hyb_pk150", "hyb_A4", "PK t_max x1.5")]
    for lr, arms in TAB.items():
        pairs.append((f"tab_{lr}_raw", f"tab_{lr}_base", "treatment summaries"))
        if "pk" in arms:
            pairs.append((f"tab_{lr}_pk", f"tab_{lr}_raw", "PK plasma insulin"))
            pairs.append((f"tab_{lr}_act", f"tab_{lr}_raw", "insulin action"))
            pairs.append((f"tab_{lr}_act", f"tab_{lr}_pk", "action vs plasma"))
    for lr in TAB:
        pairs.append(("hyb_A4", f"tab_{lr}_raw", "hybrid A4 vs learner, same treatment inputs"))
        pairs.append(("hyb_A0", f"tab_{lr}_base", "hybrid A0 vs learner, no treatment inputs"))
    pairs += [("hyb_A4", "persist", "hybrid A4 vs persistence"), ("hyb_A4", "linear", "hybrid A4 vs linear")]
    for lr in ("xgb", "cat"):
        pairs += [(f"tab_{lr}_stack_A4", f"tab_{lr}_raw", "stack: add treatment-aware hybrid trajectory"),
                  (f"tab_{lr}_stack_A4", f"tab_{lr}_stack_A0raw", "stack: treatment-aware vs no-treatment trajectory"),
                  (f"tab_{lr}_stack_A4", f"tab_{lr}_stack_A0", "stack: whole treatment package"),
                  (f"tab_{lr}_stack_A0", f"tab_{lr}_base", "stack: hybrid trajectory without treatment"),
                  (f"tab_{lr}_stack_A4", "hyb_A4", "stack vs hybrid A4")]
        for other in ("tab_ridge_raw", "tab_xgb_raw", "tab_cat_raw", "tab_xgb_act", "tab_xgb_pk", "persist", "linear"):
            pairs.append((f"tab_{lr}_stack_A4", other, "stack vs comparator"))
    crow = []
    for a_, b_, name in pairs:
        if a_ not in preds or b_ not in preds:
            continue
        for h in HORIZONS:
            oka, ea, _ = errors_at(w, preds[a_], h, original)
            okb, eb, _ = errors_at(w, preds[b_], h, original)
            for sub, mask in subsets.items():
                if h != 60 and sub not in ("insulin",):
                    continue
                take = mask & oka & okb
                if len(set(person[take])) < 3:
                    continue
                r = dict(added=a_, reference=b_, contrast=name, subset=sub, horizon=h,
                         **contrast(person, take, ea, eb))
                if h == 60 and a_ in seeds and b_ in seeds and seeds[a_].shape[0] == seeds[b_].shape[0] > 1:
                    sd = [float(np.sqrt(errors_at(w, sa, 60, original)[1][take].mean())
                                - np.sqrt(errors_at(w, sb, 60, original)[1][take].mean()))
                          for sa, sb in zip(seeds[a_], seeds[b_])]
                    r.update(seed_deltas=json.dumps([round(x, 3) for x in sd]), seed_delta_sd=float(np.std(sd, ddof=1)))
                crow.append(r)
    pd.DataFrame(crow).to_csv(out / "contrasts.csv", index=False)
    # ------------------------------------------------------------------ incident events (native readings within 120 min)
    g0 = w.hist_g[:, -1]
    ev = []
    sel_ins = subsets["insulin"]
    day = np.floor(m.day.to_numpy(float)).astype(int)
    for key, Pm in preds.items():
        for name, thr, below in (("incident hypo <70", 70.0, True), ("incident hyper >180", 180.0, False)):
            start_ok = (g0 >= thr) if below else (g0 <= thr)
            rows_ = sel_ins & start_ok & np.isfinite(g0)
            M = w.tgt_mask & rows_[:, None]
            Y = np.where(M, w.tgt_g, np.nan)
            Pp = np.where(M, Pm, np.nan)
            with np.errstate(all="ignore"):
                te = (np.nanmin(Y, 1) < thr) if below else (np.nanmax(Y, 1) > thr)
                pe = (np.nanmin(Pp, 1) < thr) if below else (np.nanmax(Pp, 1) > thr)
            te &= rows_
            pe &= rows_
            pdays = len(set(zip(m.sid[rows_], day[rows_])))
            tp = int((te & pe).sum())
            ev.append(dict(model=key, event=name, windows=int(rows_.sum()), events=int(te.sum()),
                           people_with_event=len(set(person[te])), true_pos=tp,
                           sensitivity=tp / max(int(te.sum()), 1), precision=tp / max(int(pe.sum()), 1),
                           false_alarms=int((pe & ~te).sum()),
                           false_alarms_per_person_day=float((pe & ~te).sum() / max(pdays, 1)), person_days=pdays))
    pd.DataFrame(ev).to_csv(out / "events.csv", index=False)
    # ------------------------------------------------------------------ error grids (descriptive, 60 min)
    from methcomp import glucose as ega
    gz = []
    for key, Pm in preds.items():
        ok, p, y = original.horizon_errors(w, Pm, 60)
        take = sel_ins & ok
        yy, pp = list(y[take]), list(np.clip(p[take], 0, None))
        for grid, z in (("clarke", ega.clarkezones(yy, pp, "mgdl")), ("parkes_type2", ega.parkeszones(2, yy, pp, "mgdl"))):
            vc = pd.Series(z).value_counts(normalize=True) * 100
            gz.append(dict(model=key, grid=grid, A=float(vc.get("A", 0)), AB=float(vc.get("A", 0) + vc.get("B", 0))))
    pd.DataFrame(gz).to_csv(out / "error_grids.csv", index=False)
    # ------------------------------------------------------------------ cohort description
    sel = sel_ins
    desc = dict(windows=int(sel.sum()), people=len(set(person[sel])),
                regimen_people=m.loc[sel].groupby("regimen").person.nunique().to_dict(),
                regimen_windows=m.loc[sel].regimen.value_counts().to_dict(),
                meal_dose_windows=int((sel & m.meal_dose_visible.to_numpy(bool)).sum()),
                meal_dose_windows_by_regimen=m.loc[sel & m.meal_dose_visible.to_numpy(bool)].regimen.value_counts().to_dict(),
                windows_by_regimen_total=m.loc[sel].regimen.value_counts().to_dict(),
                intervening_event=int((sel & m.intervening_event.to_numpy(bool)).sum()),
                frozen_overlap=int((sel & m.legacy_common.to_numpy(bool)).sum()),
                lookback_incomplete=int((sel & ~m.lookback_complete.to_numpy(bool)).sum()),
                no_insulin_windows=int(subsets["no_insulin"].sum()),
                no_insulin_people=len(set(person[subsets["no_insulin"]])),
                models=sorted(preds))
    (out / "cohort.json").write_text(json.dumps(desc, indent=1, default=str))
    print(json.dumps(desc, default=str)[:1500])
    show = R[(R.subset == "insulin") & (R.horizon == 60)][["label", "rmse", "lo95", "hi95", "seed_sd"]]
    print(show.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
