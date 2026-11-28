"""Paper 2: exogenous plasma insulin from subcutaneous doses (inputs only).

Absorption: two-compartment subcutaneous model of Hovorka et al. 2004 per insulin class c,
    S1' = u - S1/tau_c,  S2' = (S1 - S2)/tau_c,  U_I = S2/tau_c          (U/min)
plasma amount   A'  = U_I - k_e * A                                     (U)
concentration   I   = 1000 * A / (V_I * BW)                             (mU/L)
For a bolus D at time 0 this has the closed form (unit dose, a = 1/tau - k_e):
    U_I(t) = t/tau^2 * exp(-t/tau)
    A(t)   = [exp(-k_e t) - exp(-t/tau) (1 + a t)] / (tau^2 a^2)
Long-acting basal analogues and the CSII basal rate are represented by their steady state, A_ss = r / k_e with r
the daily long-acting dose / 1440 (U/min) or the current pump rate / 60 (U/min).

tau_c is chosen so that the PLASMA concentration peaks at the label t_max of the class (configs/insulin_pk.csv,
values and sources verified before the analysis-plan freeze); k_e and V_I are the Hovorka 2004 population values
(same file). Premixes are split into their soluble and protamine fractions (configs/shanghai_drug_classes.csv).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PK_CSV = ROOT / "configs/insulin_pk.csv"
COMPONENTS = ["rapid", "regular", "nph"]          # bolus components (long acting -> steady state)


def load_pk(path=PK_CSV) -> dict:
    """configs/insulin_pk.csv: key,value,unit,source. Keys: ke, VI, tmax_rapid, tmax_regular, tmax_nph."""
    P = pd.read_csv(path)
    out = {r.key: float(r.value) for r in P.itertuples() if pd.notna(r.value)}
    missing = {"ke", "VI", "tmax_rapid", "tmax_regular", "tmax_nph"} - set(out)
    if missing:
        raise ValueError(f"insulin_pk.csv lacks verified values for {sorted(missing)}")
    return out


def appearance(t, tau):
    """Unit-dose appearance rate U_I(t) (1/min); 0 for t < 0."""
    t = np.asarray(t, float)
    return np.where(t >= 0, t / tau ** 2 * np.exp(-np.clip(t, 0, None) / tau), 0.0)


def plasma_amount(t, tau, ke):
    """Unit-dose plasma amount A(t) (dimensionless fraction of the dose); 0 for t < 0."""
    t = np.clip(np.asarray(t, float), 0, None)
    a = 1.0 / tau - ke
    if abs(a) < 1e-9:
        val = t ** 2 / (2 * tau ** 2) * np.exp(-ke * t)
    else:
        val = (np.exp(-ke * t) - np.exp(-t / tau) * (1 + a * t)) / (tau ** 2 * a ** 2)
    return np.where(np.asarray(t) > 0, val, 0.0)


def plasma_peak_time(tau, ke):
    """Time of the maximum of A(t) (min), by dense search."""
    t = np.linspace(0, 20 * tau + 100, 40001)
    return float(t[np.argmax(plasma_amount(t, tau, ke))])


@lru_cache(maxsize=None)
def tau_for_peak(tmax_plasma: float, ke: float) -> float:
    """Absorption time constant tau such that the plasma amount peaks at tmax_plasma (bisection; the peak time
    increases monotonically with tau)."""
    lo, hi = 1.0, 5000.0
    if plasma_peak_time(lo, ke) > tmax_plasma:
        raise ValueError("tmax below the reachable range")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if plasma_peak_time(mid, ke) < tmax_plasma:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def class_taus(pk: dict) -> dict:
    return {c: tau_for_peak(pk[f"tmax_{c}"], pk["ke"]) for c in COMPONENTS}


def exo_concentration(grid_min, doses, basal_u_per_min, bw_kg, pk, taus=None):
    """Exogenous plasma insulin (mU/L) on grid_min (minutes relative to t0).
    doses: iterable of (offset_min, iu, rapid_frac, regular_frac, nph_frac) for bolus components.
    basal_u_per_min: steady-state basal appearance (long-acting + pump), U/min."""
    taus = taus or class_taus(pk)
    g = np.asarray(grid_min, float)
    A = np.full_like(g, basal_u_per_min / pk["ke"])
    for off, iu, fr, fg, fn in doses:
        for c, f in zip(COMPONENTS, (fr, fg, fn)):
            if f > 0 and iu > 0:
                A = A + iu * f * plasma_amount(g - off, taus[c], pk["ke"])
    return 1000.0 * A / (pk["VI"] * bw_kg)


def rk4_reference(grid_min, doses, basal_u_per_min, bw_kg, pk, taus=None, dt=0.05, t_start=-1440.0):
    """Numerical reference (RK4 of the compartment ODEs) for the unit tests."""
    taus = taus or class_taus(pk)
    ke = pk["ke"]
    S = {c: np.zeros(2) for c in COMPONENTS}
    A = basal_u_per_min / ke
    out, t = [], t_start
    targets = list(np.asarray(grid_min, float))
    pend = sorted(doses, key=lambda d: d[0])

    def f(state, A):
        dS = {}
        U = 0.0
        for c in COMPONENTS:
            s1, s2 = state[c]
            dS[c] = np.array([-s1 / taus[c], (s1 - s2) / taus[c]])
            U += s2 / taus[c]
        return dS, U + basal_u_per_min - ke * A

    k = 0
    while k < len(targets):
        while pend and pend[0][0] <= t + 1e-9:
            off, iu, fr, fg, fn = pend.pop(0)
            for c, fz in zip(COMPONENTS, (fr, fg, fn)):
                S[c][0] += iu * fz
        if abs(t - targets[k]) < dt / 2:
            out.append(1000.0 * A / (pk["VI"] * bw_kg))
            k += 1
            continue
        d1, a1 = f(S, A)
        s2 = {c: S[c] + 0.5 * dt * d1[c] for c in COMPONENTS}; d2, a2 = f(s2, A + 0.5 * dt * a1)
        s3 = {c: S[c] + 0.5 * dt * d2[c] for c in COMPONENTS}; d3, a3 = f(s3, A + 0.5 * dt * a2)
        s4 = {c: S[c] + dt * d3[c] for c in COMPONENTS}; d4, a4 = f(s4, A + dt * a3)
        S = {c: S[c] + dt / 6 * (d1[c] + 2 * d2[c] + 2 * d3[c] + d4[c]) for c in COMPONENTS}
        A = A + dt / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
        t += dt
    return np.array(out)


def math_check():
    """Integral of the unit appearance is 1 (sanity)."""
    t = np.linspace(0, 3000, 300001)
    return float(np.trapezoid(appearance(t, 60.0), t))


if __name__ == "__main__":
    print("integral of unit appearance:", round(math_check(), 6))
    print("tau->plasma peak:", {tau: round(plasma_peak_time(tau, 0.138), 1) for tau in (30, 55, 100, 300)})
