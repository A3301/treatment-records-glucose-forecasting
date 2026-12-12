"""Figure 1: study design and proposed model, drawn in inch coordinates at the printed width (17.4 cm).

Numbers are read from results/ so that the schematic matches the text. The script checks that every text artist
lies inside its box and that no two text artists overlap, and stops with an error otherwise.

Usage: python build_figure_1.py --rev <deposit root>
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle  # noqa: E402

W, H = 17.4 / 2.54, 3.05
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "pdf.fonttype": 42, "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
ACC, ACC_T = "#D55E00", "#FBE3D3"
C = [("#0072B2", "#DCEBF6"), (ACC, ACC_T), ("#009E73", "#D8F0E8"), ("#6A3D9A", "#E9E0F2")]
CSII, SC = "#0072B2", "#CC79A7"
BODY = "#1A1A1A"


def fmt(v):
    return f"{v:.2f}".replace("-", "−")


def box(ax, x, y, w, h, col, tint, num, title, boxes):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.08", fc=tint, ec=col, lw=1.0))
    ax.add_patch(FancyBboxPatch((x, y + h - 0.34), w, 0.34, boxstyle="round,pad=0,rounding_size=0.08", fc=col,
                                ec=col, lw=1.0))
    ax.add_patch(Rectangle((x, y + h - 0.34), w, 0.12, fc=col, ec=col, lw=0))
    ax.text(x + 0.10, y + h - 0.17, f"{num}  {title}", color="white", fontsize=8.5, fontweight="bold",
            va="center", ha="left")
    boxes.append((x, y, w, h))


def text_lines(ax, x, y, lines, dy=0.155, **kw):
    for i, ln in enumerate(lines):
        bold = ln.startswith("**")
        ax.text(x, y - i * dy, ln.strip("*"), fontsize=8, va="top", ha="left", color=kw.get("color", BODY),
                fontweight="bold" if bold else "normal")


def glucose_trace(ax, x0, x1, ybase, amp, n=60, seed=3):
    t = np.linspace(0, 1, n)
    g = 0.45 * np.sin(2 * np.pi * (t * 1.3 + 0.1)) + 0.25 * np.sin(2 * np.pi * t * 3.1) + 0.6 * t
    g = (g - g.min()) / (g.max() - g.min())
    ax.plot(x0 + (x1 - x0) * t, ybase + amp * g, color="#4D4D4D", lw=1.1, solid_capstyle="round")
    return ybase + amp * g[-1]


def icon_sensor(ax, cx, cy, r=0.085, col="#0072B2"):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=col, lw=1.0))
    ax.add_patch(Circle((cx, cy), r * 0.42, fc=col, ec=col))


def icon_plate(ax, cx, cy, r=0.085, col="#E69F00"):
    ax.add_patch(Circle((cx, cy), r, fc="white", ec=col, lw=1.0))
    ax.add_patch(Circle((cx, cy), r * 0.62, fc="none", ec=col, lw=0.8))


def icon_pen(ax, cx, cy, col=CSII):
    ax.add_patch(FancyBboxPatch((cx - 0.10, cy - 0.028), 0.17, 0.056, boxstyle="round,pad=0,rounding_size=0.02",
                                fc=SC, ec=SC))
    ax.add_patch(Rectangle((cx + 0.07, cy - 0.012), 0.04, 0.024, fc="#666666", ec="none"))


def icon_pump(ax, cx, cy):
    ax.add_patch(FancyBboxPatch((cx - 0.08, cy - 0.06), 0.16, 0.12, boxstyle="round,pad=0,rounding_size=0.025",
                                fc=CSII, ec=CSII))
    ax.add_patch(Rectangle((cx - 0.05, cy - 0.01), 0.10, 0.045, fc="white", ec="none"))


def icon_pill(ax, cx, cy):
    ax.add_patch(FancyBboxPatch((cx - 0.085, cy - 0.032), 0.085, 0.064, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="#009E73", ec="#009E73"))
    ax.add_patch(FancyBboxPatch((cx, cy - 0.032), 0.085, 0.064, boxstyle="round,pad=0,rounding_size=0.03",
                                fc="white", ec="#009E73", lw=0.9))


def arrow(ax, x0, x1, y, col="#4D4D4D"):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>,head_length=0.55,head_width=0.35",
                                 mutation_scale=10, color=col, lw=1.4, shrinkA=0, shrinkB=0))


def check(fig, ax, boxes):
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    inv = ax.transData.inverted()
    ext = []
    for t in ax.texts:
        bb = t.get_window_extent(r)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        inside = [b for b in boxes if x0 >= b[0] + 0.03 and x1 <= b[0] + b[2] - 0.03 and y0 >= b[1] + 0.02
                  and y1 <= b[1] + b[3] - 0.01]
        if not inside:
            raise SystemExit(f"text outside its box: {t.get_text()!r} ({x0:.2f}-{x1:.2f}, {y0:.2f}-{y1:.2f})")
        ext.append((t.get_text(), x0, y0, x1, y1))
    for i in range(len(ext)):
        for j in range(i + 1, len(ext)):
            a, b = ext[i], ext[j]
            if a[1] < b[3] and b[1] < a[3] and a[2] < b[4] and b[2] < a[4]:
                raise SystemExit(f"overlapping text: {a[0]!r} / {b[0]!r}")
    print("figure 1 geometry check passed:", len(ext), "text artists")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rev", type=Path, required=True)
    a = ap.parse_args()
    res = a.rev / "results"
    coh = json.loads((res / "cohort.json").read_text())
    con = pd.read_csv(res / "contrasts.csv")
    con = con[(con.added == "tab_cat_raw") & (con.reference == "tab_cat_base") & (con.horizon == 60)].set_index("subset")
    PR = pd.read_csv(res / "person_rmse_60.csv", index_col=0)
    n_lower, n_people = int((PR.tab_cat_raw < PR.tab_cat_base).sum()), len(PR)

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    bw, gap, y0, bh = 1.52, 0.21, 0.08, 2.88
    xs = [0.04 + i * (bw + gap) for i in range(4)]
    boxes = []
    titles = ["Meal windows", "Proposed model", "Validation", "Result at 60 min"]
    for i, x in enumerate(xs):
        box(ax, x, y0, bw, bh, C[i][0], C[i][1], i + 1, titles[i], boxes)
    for i in range(3):
        arrow(ax, xs[i] + bw + 0.03, xs[i + 1] - 0.03, y0 + bh / 2)

    # 1 ---------------------------------------------------------------- meal windows
    x = xs[0]
    tx = x + 0.10 + 0.86
    glucose_trace(ax, x + 0.10, tx, 2.02, 0.34)
    ax.plot([tx, tx], [1.86, 2.46], color=ACC, lw=1.0, ls=(0, (3, 2)))
    ax.text(tx + 0.03, 2.50, r"$\mathbf{t_0}$", color=ACC, fontsize=8, fontweight="bold", va="top", ha="left")
    fx = np.linspace(tx + 0.07, x + bw - 0.10, 6)
    fy = 2.36 - 0.05 * np.arange(6) ** 1.2
    ax.scatter(fx, fy, s=9, color="#4D4D4D", zorder=3)
    for k, tt in enumerate((x + 0.28, x + 0.55, tx - 0.14)):
        ax.add_patch(plt.Polygon([[tt - 0.035, 1.88], [tt + 0.035, 1.88], [tt, 1.95]], color=SC if k else CSII))
    ax.text(x + 0.10, 1.80, "History 180 min", fontsize=8, va="top", ha="left", color=BODY)
    ax.text(x + bw - 0.06, 1.80, "120 min", fontsize=8, va="top", ha="right", color=BODY)
    text_lines(ax, x + 0.10, 1.50, ["**ShanghaiT2DM", f"{coh['people']} people on insulin",
                                    f"{coh['windows']:,} meal windows", f"+{coh['no_insulin_people']} people without",
                                    f"insulin for training", "", "Records stamped ≤ $t_0$;",
                                    "no future-based selection"], dy=0.16)

    # 2 ---------------------------------------------------------------- proposed model
    x = xs[1]
    icons = [icon_sensor, icon_plate, icon_pen, icon_pump, icon_pill]
    ix = np.linspace(x + 0.20, x + bw - 0.20, 5)
    for f, cx in zip(icons, ix):
        f(ax, cx, 2.28)
    for cx in ix:
        ax.add_patch(FancyArrowPatch((cx, 2.17), (x + bw / 2 + (cx - (x + bw / 2)) * 0.35, 1.93),
                                     arrowstyle="-|>,head_length=0.35,head_width=0.22", mutation_scale=10,
                                     color="#8C8C8C", lw=0.7, shrinkA=0, shrinkB=0))
    ax.add_patch(FancyBboxPatch((x + 0.30, 1.66), bw - 0.60, 0.27, boxstyle="round,pad=0,rounding_size=0.13",
                                fc=ACC, ec=ACC))
    ax.text(x + bw / 2, 1.795, "CatBoost", color="white", fontsize=8.5, fontweight="bold", ha="center", va="center")
    text_lines(ax, x + 0.10, 1.53, ["CGM, meal, clock time,", "person features", "**+ 22 treatment features",
                                    "insulin by class and time,", "pump rate, bolus timing,",
                                    "meal-time dose, drugs"], dy=0.16)
    ax.text(x + 0.10, 0.36, "Output: 0\u2013120 min curve", fontsize=8, va="center", ha="left", color=BODY)

    # 3 ---------------------------------------------------------------- validation
    x = xs[2]
    for k in range(5):
        cx = x + 0.17 + k * 0.27
        col = C[2][0] if k == 2 else "#B8D9CC"
        ax.add_patch(FancyBboxPatch((cx - 0.10, 1.98), 0.20, 0.40, boxstyle="round,pad=0,rounding_size=0.04",
                                    fc=col, ec="none"))
        for j in range(3):
            ax.add_patch(Circle((cx, 2.30 - j * 0.12), 0.035, fc="white", ec="none"))
    ax.text(x + 0.17 + 2 * 0.27, 1.92, "test", fontsize=8, ha="center", va="top", color=C[2][0], fontweight="bold")
    text_lines(ax, x + 0.10, 1.66, ["5 folds split by person", "Tuning on an inner 20%", "of training people",
                                    "3 seeds per model", "", "**Same splits and inputs:", "ridge, XGBoost, CatBoost,",
                                    "hybrid ODE, persistence"], dy=0.16)

    # 4 ---------------------------------------------------------------- result
    x = xs[3]
    rows = [("insulin", "All", ACC), ("insulin_csii", "CSII", CSII), ("insulin_sc", "Injections", SC)]
    zx, scale = x + 1.08, 0.075          # inches per mg/dL; zero line inside the box
    ax.plot([zx, zx], [1.70, 2.42], color="#4D4D4D", lw=0.8)
    for k, (sub, lab, col) in enumerate(rows):
        r = con.loc[sub]
        yy = 2.30 - k * 0.24
        ax.add_patch(Rectangle((zx + r.person_mean_delta * scale, yy - 0.075), -r.person_mean_delta * scale, 0.15,
                               fc=col, ec="none"))
        ax.errorbar([zx + r.person_mean_delta * scale], [yy], xerr=[[(r.person_mean_delta - r.person_lo95) * scale],
                    [(r.person_hi95 - r.person_mean_delta) * scale]], fmt="none", ecolor="#1A1A1A", elinewidth=0.9,
                    capsize=2.2)
        ax.text(x + 0.10, yy, lab, fontsize=8, va="center", ha="left", color=BODY)
    ax.text(zx - 0.02, 1.66, "\u2190 lower error", fontsize=8, va="top", ha="right", color=BODY)
    text_lines(ax, x + 0.10, 1.40, ["**Per-person RMSE change", "with records (mg/dL)",
                                    f"All: {fmt(con.loc['insulin'].person_mean_delta)}",
                                    f"CSII: {fmt(con.loc['insulin_csii'].person_mean_delta)}",
                                    f"Injections: {fmt(con.loc['insulin_sc'].person_mean_delta)}"], dy=0.16)
    ax.text(x + 0.10, 0.36, f"Lower in {n_lower} of {n_people} people", fontsize=8.5, fontweight="bold",
            color=ACC, va="center", ha="left")
    check(fig, ax, boxes)
    out = a.rev / "figures"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "Figure_1.pdf")
    fig.savefig(out / "Figure_1.png", dpi=600)


if __name__ == "__main__":
    main()
