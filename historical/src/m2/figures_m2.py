"""Paper 2 figures (figures/paper2/, 300 dpi PNG + vector PDF with embedded TrueType fonts).

File (figures/paper2/)   Manuscript      Content
fig1_pk_curves           Suppl. Fig. S1  simulated exogenous plasma insulin after a 10-U dose (70 kg) per insulin
                                         component / premix (inputs only)
fig3_m2_h5               Fig. 2          per-person 60-min RMSE, proposed vs proposed without treatment inputs (H5)
fig2_m2_horizons         Fig. 3          RMSE by horizon, insulin-treated persons
fig4_m2_examples         Fig. 4          example windows with a meal-time insulin dose

Visual revision M2-K-4 (hakem_sureci/yazisma.md M-045): the Paper 1 conventions of src/figures.py are applied here
(Okabe-Ito palette without yellow, one fixed model style map shared with Paper 1, 16 cm width with final 8-10 pt
text, panel letters, legends outside the data, PNG 300 dpi + vector PDF). Only the presentation changed; every
plotted value is computed from the same result and prediction files, with the same code, as before.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
ROOT = HERE.parents[1]
FIG = ROOT / "figures/paper2"
RES = ROOT / "results/m2"
W = 6.3                                    # figure width in inches (16 cm, the width build_docx.py embeds at)
HORIZONS = [30, 60, 90, 120]

# ---------------------------------------------------------------------------------------------------------------
# Fixed model style map, copied from src/figures.py (Paper 1) so that models present in both papers keep the same
# colour, marker and line style; keep the two in sync. Okabe-Ito colours, yellow (#F0E442) not used.
# Line style encodes the model family as in Paper 1: solid = proposed; dashed = gradient boosting; dash-dot = deep
# sequence model; short dashes = physics-free neural ODE; dotted = simple baselines. The proposed model without
# treatment inputs (the H5 comparator) has its own style, not used in Paper 1: black, open circle, long dashes.
# ---------------------------------------------------------------------------------------------------------------
VERMILLION, BLUE, SKY, GREEN = "#D55E00", "#0072B2", "#56B4E9", "#009E73"
PURPLE, ORANGE, BLACK, GREY, DARK = "#CC79A7", "#E69F00", "#000000", "#999999", "#555555"
DASH, DASHDOT, SHORT, DOT, LONG = (0, (5, 2)), (0, (5, 1.5, 1, 1.5)), (0, (2.5, 1.2)), (0, (1, 1.5)), (0, (9, 2.5))
TWIN = "Proposed without treatment inputs"        # one short label for the H5 comparator in Figs 2-4
STYLE = {
    "full":       dict(c=VERMILLION, m="o", ls="-",     label="Proposed"),
    "no_insulin": dict(c=BLACK,      m="o", ls=LONG,    hollow=True, label=TWIN),
    "catboost":   dict(c=BLUE,       m="s", ls=DASH,    label="CatBoost"),
    "xgb":        dict(c=SKY,        m="D", ls=DASH,    label="XGBoost"),
    "lstm":       dict(c=GREEN,      m="^", ls=DASHDOT, label="LSTM"),
    "neural_ode": dict(c=PURPLE,     m="v", ls=SHORT,   label="Physics-free neural ODE"),
    "ridge":      dict(c=DARK,       m="h", ls=DOT,     label="Ridge"),
    "persist":    dict(c=GREY,       m="x", ls=DOT,     label="Persistence"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 8.5, "axes.labelsize": 8.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.titlelocation": "left", "mathtext.fontset": "dejavusans",
    "pdf.fonttype": 42, "ps.fonttype": 42,               # TrueType fonts embedded in the PDF
})


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    if fig.get_layout_engine() is None and not getattr(fig, "_manual_layout", False):
        fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=300)
    fig.savefig(FIG / f"{name}.pdf", metadata={"CreationDate": None})   # no timestamp: identical re-runs, same hash
    plt.close(fig)
    print("wrote", name)


def _letter(k: int) -> str:
    return rf"$\mathbf{{{'abcdefgh'[k]}}}$   "


def _errbar(ax, x, y, lo, hi, m):
    """Point estimate with person-bootstrap 95 % CI in the model's fixed style (as in Paper 1)."""
    s = STYLE[m]
    main = m == "full"
    hollow = s.get("hollow", False)
    x, y, lo, hi = (np.asarray(v, dtype=float) for v in (x, y, lo, hi))
    return ax.errorbar(x, y, yerr=[y - lo, hi - y], color=s["c"], marker=s["m"], ls=s["ls"],
                       lw=1.6 if main else 0.9, ms=5 if main else 4.2, mfc="white" if hollow else s["c"],
                       mec=s["c"], mew=1.0, elinewidth=1.0 if main else 0.7, capsize=1.6, capthick=0.7,
                       zorder=5 if main else 3, label=s["label"])


def fig1_pk_curves():
    """Suppl. Fig. S1: simulated exogenous plasma insulin (mU/L, insulin_pk.exo_concentration) after one 10-U s.c.
    bolus in a 70-kg person, per bolus component and for two premixes. Long-acting insulin is not drawn (steady
    state in the model)."""
    import insulin_pk as PK
    pk = PK.load_pk(); taus = PK.class_taus(pk)
    t = np.arange(0, 12 * 60 + 1, 1.0)
    tm = {c: f"{pk[f'tmax_{c}']:.0f}" for c in PK.COMPONENTS}
    rows = [(f"Rapid-acting analogue (label $t_\\mathrm{{max}}$ {tm['rapid']} min)", (1, 0, 0), VERMILLION, "-"),
            (f"Regular human (label $t_\\mathrm{{max}}$ {tm['regular']} min)", (0, 1, 0), BLUE, "-"),
            (f"NPH / protamine (label $t_\\mathrm{{max}}$ {tm['nph']} min)", (0, 0, 1), GREEN, "-"),
            ("Biphasic aspart 30 (30 % rapid + 70 % protamine)", (0.3, 0, 0.7), ORANGE, DASH),
            ("Human 70/30 (30 % regular + 70 % NPH)", (0, 0.3, 0.7), PURPLE, DASH)]
    fig, ax = plt.subplots(figsize=(W, 4.1), layout="constrained")
    for lab, (fr, fg, fn), c, ls in rows:
        y = PK.exo_concentration(t, [(0.0, 10.0, fr, fg, fn)], 0.0, 70.0, pk, taus)
        ax.plot(t / 60, y, color=c, ls=ls, lw=1.5, label=lab)
        k = int(np.argmax(y))
        ax.plot(t[k] / 60, y[k], "o", ms=4, color=c, zorder=4)
    ax.set_xlabel("Time after a 10-U s.c. dose (h)")
    ax.set_ylabel("Simulated exogenous plasma insulin (mU/L)")
    ax.set_xlim(0, 12); ax.set_ylim(bottom=0)
    ax.set_xticks(range(0, 13, 2))
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    h.append(Line2D([], [], ls="none", marker="o", ms=4, color="0.35")); lab.append("Model peak")
    fig.legend(h, lab, loc="outside lower center", ncol=2, handlelength=2.6, columnspacing=1.8)
    save(fig, "fig1_pk_curves")


def fig2_horizons():
    """Fig. 3: RMSE by horizon in insulin-treated persons (results/m2/m2_results.csv) with person-bootstrap 95 % CI.
    Every model is evaluated at the same four horizons (30/60/90/120 min). The points of the different models are
    shifted horizontally by `step` minutes each only so that their CIs do not overlap; the shift has no meaning and
    the grey bands mark the common horizons (stated in the figure caption)."""
    R = pd.read_csv(RES / "m2_results.csv")
    R = R[R.population == "insulin"]
    show = [m for m in ["full", "no_insulin", "catboost", "xgb", "lstm", "neural_ode", "ridge", "persist"]
            if m in set(R.model)]
    k, step = len(show), 1.6
    half = (k - 1) / 2 * step + step
    fig, ax = plt.subplots(figsize=(W, 3.8), layout="constrained")
    for h in HORIZONS:
        ax.axvspan(h - half, h + half, color="0.94", lw=0, zorder=0)
    for j, m in enumerate(show):
        d = R[R.model == m].sort_values("horizon")
        _errbar(ax, d.horizon + (j - (k - 1) / 2) * step, d.rmse, d.rmse_lo, d.rmse_hi, m)   # offset: display only
    ax.set_xticks(HORIZONS)
    ax.set_xlim(HORIZONS[0] - half - 4, HORIZONS[-1] + half + 4)
    ax.set_xlabel("Forecast horizon (min)"); ax.set_ylabel("RMSE (mg/dL)")
    ax.grid(axis="y", color="0.9", lw=0.5)
    ax.set_axisbelow(True)
    h, lab = ax.get_legend_handles_labels()
    fig.legend(h, lab, loc="outside lower center", ncol=4, handlelength=2.2, handletextpad=0.5, columnspacing=1.0)
    save(fig, "fig2_m2_horizons")


def fig3_h5():
    """Fig. 2: per-person RMSE at 60 min, proposed vs proposed without treatment inputs, insulin-treated persons,
    by insulin regimen (prep_m2.regimen: CSII if any pump record, else s.c. injections if any s.c. record, else not
    recorded). The 'none' group is one insulin-treated person without s.c./pump records; kept in the analysis."""
    sys.path.insert(0, str(HERE))
    import run_m2 as R
    w, _, _, _ = R.load_m2()
    P = {m: np.load(R.OUTP / f"{m}.npz")["pred"] for m in ("full", "no_insulin")}
    person = w.meta.person.to_numpy()
    sel = w.meta.person_insulin.astype(bool).to_numpy()
    reg = w.meta.regimen.to_numpy()
    rm = {}
    for m, p in P.items():
        ok, pp, y = R.horizon_errors(w, p, 60); ok &= sel
        rm[m] = pd.DataFrame({"p": person[ok], "e2": (pp[ok] - y[ok]) ** 2, "r": reg[ok]}).groupby(["p", "r"]).e2.mean() ** 0.5
    D = pd.concat(rm, axis=1).reset_index()
    print("Fig. 2: persons per regimen", D.r.value_counts().to_dict(), "| below diagonal (proposed better):",
          int((D.full < D.no_insulin).sum()), "of", len(D))
    fig = plt.figure(figsize=(W, 3.9))
    fig._manual_layout = True
    ax = fig.add_axes([0.105, 0.13, 3.3 / W, 3.3 / 3.9])          # square data area, 3.3 in
    groups = (("csii", "Pump (CSII)", BLUE, "o", False), ("sc", "Injections (s.c.)", ORANGE, "s", False),
              ("none", "Insulin-treated; regimen\nnot recorded", BLACK, "^", True))
    for r, lab, c, mk, hollow in groups:
        d = D[D.r == r]
        if len(d):
            ax.scatter(d.no_insulin, d.full, s=22, marker=mk, label=f"{lab}, n = {len(d)}", zorder=3,
                       facecolor="white" if hollow else c, edgecolor=c if hollow else "white", lw=0.9 if hollow else 0.5)
    lim = [min(D.no_insulin.min(), D.full.min()) - 2, max(D.no_insulin.max(), D.full.max()) + 2]
    ax.plot(lim, lim, color="0.6", lw=0.8, zorder=1)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    for a in (ax.xaxis, ax.yaxis):
        a.set_major_locator(MultipleLocator(20))
    ax.text(0.97, 0.03, "Proposed\nbetter", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.4")
    ax.text(0.03, 0.97, "Without treatment\ninputs better", transform=ax.transAxes, ha="left", va="top", fontsize=8,
            color="0.4")
    ax.set_xlabel("60-min RMSE, proposed without treatment inputs (mg/dL)"); ax.set_ylabel("60-min RMSE, proposed (mg/dL)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.06, 1.0), title="Insulin regimen (n = persons)", alignment="left",
              handletextpad=0.6, labelspacing=0.9)
    save(fig, "fig3_m2_h5")


def fig4_examples():
    """Fig. 4: example windows with a meal-time insulin dose; selection rule fixed in advance (quartiles of the
    proposed model's |error| at the 60-min horizon among insulin-treated windows with meal_dose_iu > 0). The time
    axis is the 5-min target grid relative to the forecast origin t0 (meal time rounded up to the 5-min grid)."""
    sys.path.insert(0, str(HERE))
    import run_m2 as R
    w, exo, _, _ = R.load_m2()
    P = {m: np.load(R.OUTP / f"{m}.npz")["pred"] for m in ("full", "no_insulin", "catboost") if (R.OUTP / f"{m}.npz").exists()}
    sel = w.meta.person_insulin.astype(bool).to_numpy() & (w.meta.meal_dose_iu.to_numpy() > 0)
    ok, p, y = R.horizon_errors(w, P["full"], 60)
    err = np.where(ok & sel, np.abs(p - y), np.nan)
    order = np.argsort(np.nan_to_num(err, nan=np.inf))
    n = int(np.sum(~np.isnan(err)))
    picks = [order[int(q * (n - 1))] for q in (0.25, 0.5, 0.75)]       # fixed rule: quartiles of |error| at 60 min
    print(f"Fig. 4: {n} candidate windows ({len(set(w.meta.person.to_numpy()[~np.isnan(err)]))} persons)")
    for k, i in enumerate(picks):
        r = w.meta.iloc[i]
        print(f"  panel {'abc'[k]}: person {r.person}, regimen {r.regimen}, meal-time dose {r.meal_dose_iu:.1f} U, "
              f"|error| at 60 min {err[i]:.1f} mg/dL")
    fig, axs = plt.subplots(1, 3, figsize=(W, 3.3), sharey=True, layout="constrained")
    th = np.arange(-180, 1, 5); tt = np.arange(5, 121, 5)
    for k, (a, i, q) in enumerate(zip(axs, picks, ("25th", "50th", "75th"))):
        a.plot(th, w.hist_g[i], color="#8C8C8C", lw=1.0, label=r"CGM history up to $t_0$ (input)")
        m = w.tgt_mask[i]
        for mk in P:
            s = STYLE[mk]
            a.plot(tt, P[mk][i], color=s["c"], ls=s["ls"], lw=1.6 if mk == "full" else 1.1, label=s["label"],
                   zorder=4 if mk == "full" else 3)
        a.plot(tt[m], w.tgt_g[i][m], "o", ms=2.6, color=BLACK, label=r"Observed CGM after $t_0$ (targets)", zorder=6)
        a.axvline(0, color="0.6", lw=0.6, zorder=1)
        a.set_title(_letter(k) + f"{q} percentile of error\nMeal-time dose {w.meta.meal_dose_iu.iloc[i]:.0f} U",
                    linespacing=1.4)
        a.set_xticks([-180, -120, -60, 0, 60, 120])
        a.set_xlim(-188, 128)
        a.grid(axis="y", color="0.9", lw=0.5)
        a.set_axisbelow(True)
    axs[0].set_ylabel("Glucose (mg/dL)")
    axs[1].set_xlabel(r"Time from forecast origin $t_0$ (min)")
    h, lab = axs[0].get_legend_handles_labels()
    want = [r"CGM history up to $t_0$ (input)", r"Observed CGM after $t_0$ (targets)"] + \
        [STYLE[mk]["label"] for mk in ("full", "no_insulin", "catboost") if mk in P]
    fig.legend([h[lab.index(x)] for x in want], want, loc="outside lower center", ncol=3, handlelength=2.6,
               columnspacing=1.8)
    save(fig, "fig4_m2_examples")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1"]
    for f in which:
        {"fig1": fig1_pk_curves, "fig2": fig2_horizons, "fig3": fig3_h5, "fig4": fig4_examples}[f]()
