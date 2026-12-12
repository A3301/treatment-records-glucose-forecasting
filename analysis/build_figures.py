"""Figures 2-5 of the manuscript, built only from the result files in results/.

Usage: python build_figures.py --rev <deposit root>
Writes figures/Figure_{2..5}.pdf and .png (600 dpi) at the printed width (Wiley: 8.4 cm single, 17.4 cm double).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

DOUBLE, SINGLE = 17.4 / 2.54, 8.4 / 2.54
PAL = dict(proposed="#D55E00", notreat="#6E6E6E", xgb="#E69F00", ridge="#56B4E9", hybrid="#009E73",
           hybrid0="#7FC8A9", persist="#B3B3B3", csii="#0072B2", sc="#CC79A7", other="#9A9A9A")
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 3,
                     "ytick.major.size": 3, "pdf.fonttype": 42, "svg.fonttype": "none",
                     "axes.spines.top": False, "axes.spines.right": False})
LEARNER = {"ridge": "Ridge regression", "xgb": "XGBoost", "cat": "CatBoost (proposed)", "hyb": "Hybrid ODE"}
SUBSET = [("insulin", "All insulin-treated"), ("insulin_csii", "CSII"), ("insulin_sc", "Injections"),
          ("insulin_meal_dose", "Meal-time dose recorded"), ("insulin_no_meal_dose", "No meal-time dose recorded")]


def fmt(v):
    return f"{v:.2f}".replace("-", "\u2212")


def save(fig, out, name):
    out.mkdir(exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=600)
    plt.close(fig)


def caption_below(ax, text, fig, dy=0.0):
    ax.text(0.5, -0.30 + dy, text, transform=ax.transAxes, ha="center", va="top", fontsize=8)


def figure2(res, out):
    PR = pd.read_csv(res / "person_rmse_60.csv", index_col=0)
    con = pd.read_csv(res / "contrasts.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 3.15), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=0.38))
    lim = (10, 80)
    a.plot(lim, lim, color="#444444", lw=0.7, ls=(0, (4, 3)), zorder=1)
    for reg, mk, lab in (("csii", "o", "CSII"), ("sc", "s", "Injections"), ("none", "^", "No regimen record")):
        d = PR[PR.regimen == reg]
        a.scatter(d.tab_cat_base, d.tab_cat_raw, s=np.clip(d.windows, 4, 60) * 0.45 + 10, marker=mk,
                  color=PAL.get(reg, PAL["other"]), alpha=0.85, edgecolor="white", lw=0.5, zorder=3, label=lab)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_aspect("equal")
    a.set_xlabel("Without treatment records, RMSE (mg/dL)")
    a.set_ylabel("Proposed model, RMSE (mg/dL)")
    n_lower = int((PR.tab_cat_raw < PR.tab_cat_base).sum())
    hl = [Line2D([], [], marker=mk, ls="", color=PAL.get(reg, PAL["other"]), ms=5, label=lab)
          for reg, mk, lab in (("csii", "o", "CSII"), ("sc", "s", "Injections"),
                               ("none", "^", "No regimen record"))]
    a.legend(handles=hl, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, handletextpad=0.2,
             columnspacing=0.8)
    caption_below(a, f"a) Per-person 60-min RMSE; lower with records in {n_lower} of {len(PR)} people", fig, dy=-0.07)
    # b) per-person differences by regimen
    rng = np.random.default_rng(7)
    xs = {"csii": 0, "sc": 1}
    ticks = []
    for reg, x in xs.items():
        d = (PR.tab_cat_raw - PR.tab_cat_base)[PR.regimen == reg]
        jit = rng.uniform(-0.18, 0.18, len(d))
        b.scatter(x + jit, d, s=14, color=PAL[reg], alpha=0.55, edgecolor="none", zorder=2)
        r = con[(con.added == "tab_cat_raw") & (con.reference == "tab_cat_base") & (con.horizon == 60) &
                (con.subset == f"insulin_{reg}")].iloc[0]
        b.errorbar(x + 0.34, r.person_mean_delta, yerr=[[r.person_mean_delta - r.person_lo95],
                                                         [r.person_hi95 - r.person_mean_delta]],
                   fmt="D", color="black", ms=4.5, capsize=2.5, lw=1.0, zorder=4)
        ticks.append(f"{'CSII' if reg == 'csii' else 'Injections'}\n({r.people} people)\n"
                     f"{fmt(r.person_mean_delta)} ({fmt(r.person_lo95)} to {fmt(r.person_hi95)})")
    b.axhline(0, color="#444444", lw=0.7, ls=(0, (4, 3)), zorder=1)
    b.set_xticks([0.12, 1.12], ticks)
    b.set_xlim(-0.4, 1.65)
    b.set_ylabel("Difference in RMSE, with − without\ntreatment records (mg/dL)")
    lo = float(min(-15, ((PR.tab_cat_raw - PR.tab_cat_base).min() // 5) * 5))
    hi = float(max(10, ((PR.tab_cat_raw - PR.tab_cat_base).max() // 5 + 1) * 5))
    b.set_ylim(lo, hi)
    b.spines["bottom"].set_visible(False)
    b.tick_params(axis="x", length=0)
    caption_below(b, "b) Differences by regimen (mean, 95% CI)", fig, dy=-0.07)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.88, bottom=0.30)
    save(fig, out, "Figure_2")


def figure3(res, out):
    con = pd.read_csv(res / "contrasts.csv")
    con = con[con.horizon == 60]
    pairs = [("ridge", "tab_ridge_raw", "tab_ridge_base"), ("xgb", "tab_xgb_raw", "tab_xgb_base"),
             ("cat", "tab_cat_raw", "tab_cat_base"), ("hyb", "hyb_A4", "hyb_A0")]
    rows = []
    for lr, a_, b_ in pairs:
        for sub, lab in SUBSET:
            r = con[(con.added == a_) & (con.reference == b_) & (con.subset == sub)].iloc[0]
            rows.append((lr, lab, r))
    fig, ax = plt.subplots(figsize=(DOUBLE, 5.2))
    y = 0
    yt, yl, sep = [], [], []
    for i, (lr, _, _) in enumerate(pairs):
        block = [r for r in rows if r[0] == lr]
        y_head = y
        ax.text(-12.4, y_head, LEARNER[lr], ha="left", va="center", fontsize=8, fontweight="bold",
                color=PAL["proposed"] if lr == "cat" else "black")
        y -= 1
        for _, lab, r in block:
            col = PAL["proposed"] if lr == "cat" else ("#333333" if lr != "hyb" else PAL["hybrid"])
            ax.errorbar(r.delta, y + 0.17, xerr=[[r.delta - r.lo95], [r.hi95 - r.delta]], fmt="o", color=col,
                        ms=4.2, capsize=2, lw=1.0, zorder=3)
            ax.errorbar(r.person_mean_delta, y - 0.17, xerr=[[r.person_mean_delta - r.person_lo95],
                                                               [r.person_hi95 - r.person_mean_delta]],
                        fmt="D", mfc="white", color=col, ms=3.8, capsize=2, lw=1.0, zorder=3)
            yt.append(y)
            yl.append(lab)
            y -= 1
        sep.append(y + 0.5)
        y -= 0.4
    ax.axvspan(-2, 2, color="#EFEFEF", zorder=0, lw=0)
    ax.axvline(0, color="#444444", lw=0.7, ls=(0, (4, 3)), zorder=1)
    ax.set_yticks(yt, yl)
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_ylim(y + 0.6, 0.7)
    ax.set_xlim(-7.6, 7.6)
    ax.set_xticks(range(-6, 7, 2))
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Difference in 60-min RMSE, with − without treatment records (mg/dL)")
    ax.text(-7.45, 0.75, "Lower error with records", ha="left", va="bottom", fontsize=8, color="#333333")
    ax.text(7.45, 0.75, "Higher error with records", ha="right", va="bottom", fontsize=8, color="#333333")
    h = [Line2D([], [], marker="o", color="#333333", ls="", ms=4.2, label="Pooled over windows (primary)"),
         Line2D([], [], marker="D", mfc="white", color="#333333", ls="", ms=3.8, label="Mean over people"),
         plt.Rectangle((0, 0), 1, 1, color="#EFEFEF", label="Equivalence margin ±2 mg/dL")]
    ax.legend(handles=h, loc="upper center", bbox_to_anchor=(0.36, -0.09), ncol=3, frameon=False,
              columnspacing=1.2, handletextpad=0.4)
    fig.subplots_adjust(left=0.27, right=0.97, top=0.95, bottom=0.15)
    # learner headings drawn in figure coordinates left of the axis
    for t in ax.texts:
        if t.get_text() in LEARNER.values():
            t.set_transform(matplotlib.transforms.blended_transform_factory(fig.transFigure, ax.transData))
            t.set_x(0.012)
    save(fig, out, "Figure_3")


def figure4(res, out):
    pv = pd.read_csv(res / "proposed_vs_comparators.csv")
    pv = pv[pv.subset == "insulin"]
    comps = [("tab_cat_base", "CatBoost without records", PAL["notreat"], "s"),
             ("tab_xgb_base", "XGBoost without records", PAL["xgb"], "v"),
             ("tab_ridge_base", "Ridge without records", PAL["ridge"], "^"),
             ("tab_xgb_raw", "XGBoost with the same records", "#8C5A00", "D"),
             ("hyb_A4", "Hybrid ODE with records", PAL["hybrid"], "P")]
    H = [30, 60, 90, 120]
    fig, b = plt.subplots(figsize=(DOUBLE, 3.0))
    off = np.linspace(-5.2, 5.2, len(comps))
    for (key, lab, col, mk), o in zip(comps, off):
        d = pv[pv.comparator == key].set_index("horizon").loc[H]
        b.errorbar(np.array(H) + o, d.delta, yerr=[d.delta - d.lo95, d.hi95 - d.delta], color=col, marker=mk,
                   ms=4.6, ls="none", capsize=2.0, elinewidth=1.0, label=lab)
    b.axhline(0, color="#444444", lw=0.7, ls=(0, (4, 3)))
    b.set_xticks(H)
    b.set_xlim(20, 130)
    b.set_xlabel("Forecast horizon (min)")
    b.set_ylabel("Proposed − comparator,\nRMSE (mg/dL)")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=3, frameon=False, handletextpad=0.3,
             columnspacing=1.2)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.80, bottom=0.17)
    save(fig, out, "Figure_4")


NICE = {"meal_dose_iu": "Meal-time dose", "pump_rate_iuh": "Pump basal rate", "min_since_bolus": "Time since bolus",
        "long_daily_iu": "Long-acting daily dose", "agi_now": "AGI with the meal", "drug_agi": "AGI (24 h)",
        "drug_biguanide": "Metformin (24 h)", "drug_sulfonylurea": "Sulfonylurea (24 h)", "drug_glinide": "Glinide (24 h)",
        "drug_dpp4": "DPP-4 inhibitor (24 h)", "drug_sglt2": "SGLT2 inhibitor (24 h)", "drug_glp1ra": "GLP-1 RA (24 h)",
        "drug_tzd": "Thiazolidinedione (24 h)"}
for c, cn in (("rapid", "Rapid-acting"), ("regular", "Regular"), ("nph", "Intermediate")):
    for h in (1, 3, 6):
        NICE[f"{c}_iu_{h}h"] = f"{cn} insulin, last {h} h"


def figure5(res, out):
    s = pd.read_csv(res / "shap_summary_60.csv").set_index("subset")
    treat = [c for c in NICE if c in s.columns]
    fig, (a, b) = plt.subplots(1, 2, figsize=(DOUBLE, 3.2), gridspec_kw=dict(width_ratios=[0.75, 1.25], wspace=0.72))
    groups = [("csii", "CSII", PAL["csii"]), ("sc", "Injections", PAL["sc"]),
              ("no_insulin", "No\ninsulin", PAL["other"])]
    for i, (g, lab, col) in enumerate(groups):
        v = 100 * s.loc[g, "treatment_share_mean"]
        a.bar(i, v, color=col, width=0.62)
        a.text(i, v + 0.6, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    a.set_xticks(range(3), [g[1] for g in groups])
    a.tick_params(axis="x", length=0)
    a.set_ylabel("Share of attribution from\ntreatment records (%)")
    a.set_ylim(0, max(100 * s.loc[[g[0] for g in groups], "treatment_share_mean"]) * 1.25 + 1)
    caption_below(a, "a) Treatment-record share", fig, dy=0.06)
    top = s.loc[["csii", "sc"], treat].max().sort_values(ascending=False).index[:8][::-1]
    yy = np.arange(len(top))
    b.barh(yy + 0.2, s.loc["csii", top], height=0.38, color=PAL["csii"], label="CSII")
    b.barh(yy - 0.2, s.loc["sc", top], height=0.38, color=PAL["sc"], label="Injections")
    b.set_yticks(yy, [NICE[c] for c in top])
    b.tick_params(axis="y", length=0)
    b.set_xlabel("Mean |SHAP| at 60 min (mg/dL)")
    b.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    caption_below(b, "b) Leading treatment features", fig, dy=0.06)
    fig.subplots_adjust(left=0.10, right=0.98, top=0.88, bottom=0.27)
    save(fig, out, "Figure_5")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", type=Path, required=True)
    ap.add_argument("--only", nargs="*", type=int)
    a = ap.parse_args()
    res, out = a.rev / "results", a.rev / "figures"
    for k, f in ((2, figure2), (3, figure3), (4, figure4), (5, figure5)):
        if not a.only or k in a.only:
            f(res, out)
            print("figure", k)


if __name__ == "__main__":
    main()
