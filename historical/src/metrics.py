"""Evaluation metrics shared by all models (docs/analiz_plani.md section 5-6).

Predictions and targets are arrays [N, 24] on the 5-min grid t0+5..t0+120 (mg/dL); `mask` marks observed targets.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from methcomp import glucose as ega
from scipy.stats import pearsonr, spearmanr, wilcoxon

STEP = 5
HORIZONS = (30, 60, 90, 120)


def hidx(h: int) -> int:
    return h // STEP - 1


def point_metrics(y, p):
    e = p - y
    return dict(n=int(len(y)), rmse=float(np.sqrt(np.mean(e ** 2))), mae=float(np.mean(np.abs(e))),
                mard=float(np.mean(np.abs(e) / y) * 100))


def zones(y, p):
    out = {}
    if len(y) == 0:
        return out
    pc = np.clip(p, 0, None)
    cz = pd.Series(ega.clarkezones(list(y), list(pc), "mgdl"))
    pz = pd.Series(ega.parkeszones(1, list(y), list(pc), "mgdl"))
    for name, z in (("clarke", cz), ("parkes1", pz)):
        vc = z.value_counts(normalize=True) * 100
        out[f"{name}_A"] = float(vc.get("A", 0))
        out[f"{name}_AB"] = float(vc.get("A", 0) + vc.get("B", 0))
        out[f"{name}_CDE"] = float(100 - out[f"{name}_AB"])
    return out


def horizon_table(Y, P, M, horizons=HORIZONS, with_zones=True) -> pd.DataFrame:
    rows = []
    for h in horizons:
        i = hidx(h)
        m = M[:, i].astype(bool)
        r = dict(horizon=h, **point_metrics(Y[m, i], P[m, i]))
        if with_zones:
            r.update(zones(Y[m, i], P[m, i]))
        rows.append(r)
    return pd.DataFrame(rows)


def events(Y, P, M, thr=180.0, above=True):
    """Event = any observed target beyond `thr` within 120 min. Prediction event = any predicted point beyond."""
    Yo = np.where(M, Y, np.nan)
    if above:
        true_ev = np.nanmax(Yo, axis=1) > thr
        pred_ev = np.nanmax(np.where(M, P, np.nan), axis=1) > thr
    else:
        true_ev = np.nanmin(Yo, axis=1) < thr
        pred_ev = np.nanmin(np.where(M, P, np.nan), axis=1) < thr
    tp = int((true_ev & pred_ev).sum()); fn = int((true_ev & ~pred_ev).sum())
    fp = int((~true_ev & pred_ev).sum()); tn = int((~true_ev & ~pred_ev).sum())
    return dict(n_events=tp + fn, sensitivity=tp / (tp + fn) if tp + fn else np.nan,
                false_alarm_rate=fp / (fp + tn) if fp + tn else np.nan,
                precision=tp / (tp + fp) if tp + fp else np.nan)


def time_lag(Y, P, M, max_shift=30):
    """Shift (min) of the predicted curve that minimises RMSE vs. the true curve (pooled over windows)."""
    best, best_s = np.inf, 0
    for s in range(0, max_shift + 1, STEP):
        k = s // STEP
        if k == 0:
            e = (P - Y)[M]
        else:
            mm = M[:, :-k] & M[:, k:]
            e = (P[:, k:] - Y[:, :-k])[mm]   # prediction at t+s compared with truth at t
        r = np.sqrt(np.mean(e ** 2))
        if r < best:
            best, best_s = r, s
    return best_s


def iauc_peak(curve, g0, mask=None):
    """iAUC (0-120 min, positive increments above g0, trapezoid) and peak of a [N,24] curve."""
    tt = np.arange(1, curve.shape[1] + 1) * STEP
    out_i, out_p = [], []
    for c, b, m in zip(curve, g0, mask if mask is not None else np.ones_like(curve, bool)):
        x = np.concatenate([[0], tt[m]]); y = np.concatenate([[b], c[m]]) - b
        out_i.append(np.trapezoid(np.clip(y, 0, None), x)); out_p.append(np.max(c[m]))
    return np.array(out_i), np.array(out_p)


def g2_metrics(Y, P, M, g0):
    ti, tp = iauc_peak(Y, g0, M)
    pi, pp = iauc_peak(P, g0, M)
    ok = M.mean(axis=1) >= 0.8
    r = {}
    for name, t, p in (("iauc", ti, pi), ("peak", tp, pp)):
        t, p = t[ok], p[ok]
        r[f"{name}_rmse"] = float(np.sqrt(np.mean((p - t) ** 2)))
        r[f"{name}_mae"] = float(np.mean(np.abs(p - t)))
        r[f"{name}_pearson"] = float(pearsonr(t, p)[0]) if np.std(p) > 0 else np.nan
        r[f"{name}_spearman"] = float(spearmanr(t, p)[0]) if np.std(p) > 0 else np.nan
    return r


def per_person_rmse(Y, P, M, sids, h=60):
    i = hidx(h)
    df = pd.DataFrame({"sid": sids, "e2": (P[:, i] - Y[:, i]) ** 2, "m": M[:, i]})
    df = df[df.m]
    return df.groupby("sid").e2.mean().pow(0.5)


def bootstrap_ci(Y, P, M, sids, h=60, n_boot=2000, seed=0, stat="rmse"):
    """Person-level bootstrap CI of pooled RMSE at horizon h."""
    i = hidx(h)
    df = pd.DataFrame({"sid": sids, "e2": (P[:, i] - Y[:, i]) ** 2, "ae": np.abs(P[:, i] - Y[:, i]), "m": M[:, i]})
    df = df[df.m]
    g = df.groupby("sid").agg(s2=("e2", "sum"), sa=("ae", "sum"), n=("e2", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    s2, sa, n = g.s2.to_numpy()[idx].sum(1), g.sa.to_numpy()[idx].sum(1), g.n.to_numpy()[idx].sum(1)
    vals = np.sqrt(s2 / n) if stat == "rmse" else sa / n
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_diff_ci(Y, P1, P2, M, sids, h=60, n_boot=2000, seed=0):
    """Person-level bootstrap CI of RMSE(P1) - RMSE(P2) (pooled) at horizon h."""
    i = hidx(h)
    df = pd.DataFrame({"sid": sids, "a": (P1[:, i] - Y[:, i]) ** 2, "b": (P2[:, i] - Y[:, i]) ** 2, "m": M[:, i]})
    df = df[df.m]
    g = df.groupby("sid").agg(a=("a", "sum"), b=("b", "sum"), n=("a", "size"))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    n = g.n.to_numpy()[idx].sum(1)
    d = np.sqrt(g.a.to_numpy()[idx].sum(1) / n) - np.sqrt(g.b.to_numpy()[idx].sum(1) / n)
    return float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def wilcoxon_holm(per_person: dict[str, pd.Series], ref: str) -> pd.DataFrame:
    """Paired Wilcoxon of per-person RMSE: ref vs each other model, Holm-adjusted."""
    rows = []
    for name, s in per_person.items():
        if name == ref:
            continue
        j = pd.concat([per_person[ref], s], axis=1, keys=["ref", "oth"]).dropna()
        stat, p = wilcoxon(j.ref, j.oth)
        rows.append(dict(comparator=name, n_persons=len(j), median_diff=float((j.ref - j.oth).median()),
                         ref_better_in=int((j.ref < j.oth).sum()), p=float(p)))
    df = pd.DataFrame(rows).sort_values("p").reset_index(drop=True)
    m = len(df)
    adj, running = [], 0.0
    for k, p in enumerate(df.p):
        running = max(running, min(1.0, (m - k) * p))
        adj.append(running)
    df["p_holm"] = adj
    return df
