"""Physiological core: meal glucose appearance (two-compartment gut, macro-dependent) + Bergman-type minimal
model with a latent (unmeasured) insulin action state. Batched fixed-step RK4 (2.5 min) in PyTorch (CPU).

States per window (units):
  G   plasma/interstitial glucose            mg/dL
  X   remote insulin action                  1/min
  Z   latent insulin signal (scaled by S_I)  1/min
  Q1  gut compartment 1                      g carbohydrate-equivalent
  Q2  gut compartment 2                      g
Dynamics:
  dQ1/dt = -ka*Q1 + meals(t)            ka = kabs / (1 + a_fat*fat + a_pro*protein + a_fib*fiber)   (per meal)
  dQ2/dt =  ka*Q1 - ka*Q2
  Ra     =  f_ra * ka * Q2                                         mg/dL/min
  dZ/dt  = -n*Z + sigma*max(G - Gb, 0)                            (glucose-driven secretion, Toffolo/Bergman-type)
  dX/dt  = -p2*(X - Z)
  dG/dt  = -(p1 + X)*G + p1*Gb + Ra + corr(state, ctx)            (corr = optional neural correction, Phase 4)
Meal carbohydrate-equivalent dose D = carbs + b_pro * protein.
History assimilation (past data only): over [t0-180, t0] the G equation receives + kappa*(g_obs - G) at observed
grid times (proportional observer / nudging), and G is reset to the observed g0 at t0. No future observation is ever used.

Parameter bounds (sigmoid-scaled) are physiological ranges commonly reported for the minimal model / oral glucose
models (Bergman 1979; Dalla Man 2002/2007); kept wide on purpose.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

STEP, HIST, HOR = 5, 180, 120
DT = 2.5   # RK4 step (min); smallest time constants (1/kabs, 1/p2) >= ~8 min
BOUNDS = {                      # (low, high)
    "Gb": (60.0, 220.0),        # basal glucose mg/dL
    "p1": (1e-3, 5e-2),         # glucose effectiveness 1/min
    "p2": (5e-3, 1e-1),         # insulin action rate 1/min
    "n": (2e-2, 3e-1),          # latent insulin clearance 1/min
    "sigma": (1e-7, 2e-4),      # insulin response gain (1/min^2 per mg/dL); log-scaled
    "kabs": (5e-3, 1.2e-1),     # gut absorption 1/min
    "f_ra": (0.5, 20.0),        # mg/dL appearance per g carbohydrate
    "a_fat": (0.0, 0.05),       # absorption slowing per g fat
    "a_pro": (0.0, 0.05),       # per g protein
    "a_fib": (0.0, 0.1),        # per g fiber
    "b_pro": (0.0, 0.5),        # g carbohydrate-equivalent per g protein
}
LOG_SCALED = {"sigma", "kabs", "p1", "p2", "n"}
PARAMS = list(BOUNDS)
PERSON_PARAMS = ["Gb", "p1", "p2", "sigma", "kabs", "f_ra"]   # person-specific in personalised variants
GLOBAL_PARAMS = ["n", "a_fat", "a_pro", "a_fib", "b_pro"]


def squash(name: str, raw: torch.Tensor) -> torch.Tensor:
    lo, hi = BOUNDS[name]
    s = torch.sigmoid(raw)
    if name in LOG_SCALED:
        return torch.exp(math.log(lo) + s * (math.log(hi) - math.log(lo)))
    return lo + s * (hi - lo)


def unsquash(name: str, val: float) -> float:
    lo, hi = BOUNDS[name]
    if name in LOG_SCALED:
        s = (math.log(val) - math.log(lo)) / (math.log(hi) - math.log(lo))
    else:
        s = (val - lo) / (hi - lo)
    s = min(max(s, 1e-4), 1 - 1e-4)
    return math.log(s / (1 - s))


DEFAULTS = {"Gb": 100.0, "p1": 0.015, "p2": 0.025, "n": 0.1, "sigma": 5e-6, "kabs": 0.03, "f_ra": 4.0,
            "a_fat": 0.005, "a_pro": 0.005, "a_fib": 0.01, "b_pro": 0.1}


# ----------------------------------------------------------------------------- meal events per window
def meal_events(meta: pd.DataFrame, ds: str, root, K: int = 4) -> tuple[np.ndarray, np.ndarray]:
    """Meals in (t0-180, t0] incl. the current one: [N, K, 5] = (offset_min rel. t0 (<=0), carbs, fat, protein, fiber)."""
    meals = pd.read_parquet(root / f"data/processed/{ds}_meals.parquet")
    by = {s: g.sort_values("t_meal") for s, g in meals.groupby("sid")}
    E = np.zeros((len(meta), K, 5), np.float32)
    Mk = np.zeros((len(meta), K), bool)
    for i, (sid, t0) in enumerate(zip(meta.sid, meta.t0)):
        g = by.get(sid)
        if g is None:
            continue
        lo = t0 - pd.Timedelta(minutes=HIST)
        sel = g[(g.t_meal > lo) & (g.t_meal <= t0)].tail(K)
        for j, (_, r) in enumerate(sel.iterrows()):
            E[i, j] = [(r.t_meal - t0).total_seconds() / 60, np.nan_to_num(r.carbs), np.nan_to_num(r.fat),
                       np.nan_to_num(r.protein), np.nan_to_num(r.fiber)]
            Mk[i, j] = True
    return E, Mk


# ----------------------------------------------------------------------------- simulator
class PhysioSim(nn.Module):
    """Batched simulator. `params` is a dict name -> tensor [N] (already squashed)."""

    def __init__(self, kappa: float = 0.2, physics: bool = True):
        super().__init__()
        self.kappa = kappa
        self.physics = physics   # False -> pure neural ODE: dG/dt = corr(G, t, ctx) (+ history observer)

    def forward(self, params, hist_g, hist_mask, meals, meal_mask, corr=None, ctx=None, return_states=False):
        N = hist_g.shape[0]
        P = params
        ev_t = meals[..., 0]                       # offsets (min, <= 0)
        carbs, fat, pro, fib = meals[..., 1], meals[..., 2], meals[..., 3], meals[..., 4]
        D = (carbs + P["b_pro"][:, None] * pro) * meal_mask       # [N,K]
        ka = P["kabs"][:, None] / (1 + P["a_fat"][:, None] * fat + P["a_pro"][:, None] * pro
                                   + P["a_fib"][:, None] * fib)   # per-meal absorption rate [N,K]
        # Per-meal gut compartments (K meals, linear => exact superposition)
        K = meals.shape[1]
        q1 = torch.zeros(N, K); q2 = torch.zeros(N, K)
        G = hist_g[:, 0].clone(); X = torch.zeros(N); Z = torch.zeros(N)
        t_start = -HIST
        n_steps = int((HIST + HOR) / DT)
        obs_t = torch.arange(-HIST, 1, STEP, dtype=torch.float32)     # history grid times
        out_future, out_hist, states = [], [], []
        given = set()

        def rhs(G, X, Z, q1, q2, t, nudge):
            Ra = P["f_ra"] * (ka * q2 * meal_mask).sum(1)
            dq1 = -ka * q1
            dq2 = ka * q1 - ka * q2
            dZ = -P["n"] * Z + P["sigma"] * torch.relu(G - P["Gb"])
            dX = -P["p2"] * (X - Z)
            if self.physics:
                dG = -(P["p1"] + X) * G + P["p1"] * P["Gb"] + Ra + nudge
                if corr is not None:
                    dG = dG + corr(G, X, Z, q2.sum(1), Ra, t, ctx)
            else:
                zero = torch.zeros_like(G)
                dG = nudge + corr(G, zero, zero, zero, zero, t, ctx)
            return dG, dX, dZ, dq1, dq2

        for k in range(n_steps + 1):
            t = t_start + k * DT
            # meal impulses at this minute
            hit = (ev_t <= t) & (ev_t > t - DT) & meal_mask if k > 0 else (ev_t <= t) & meal_mask
            q1 = q1 + D * hit
            if t <= 0 and (t % STEP == 0):
                j = int((t + HIST) // STEP)
                out_hist.append(G)
                if t == 0:
                    G = torch.where(hist_mask[:, -1], hist_g[:, -1], G)   # assimilate g0
            if t > 0 and (t % STEP == 0):
                out_future.append(G)
                if return_states:
                    states.append(torch.stack([G, X, Z, q2.sum(1), P["f_ra"] * (ka * q2 * meal_mask).sum(1)], -1))
            if k == n_steps:
                break
            # observer nudge during history (piecewise-constant, uses the last observed grid value <= t)
            if t < 0:
                j = int((t + HIST) // STEP)
                obs = hist_g[:, j]; m = hist_mask[:, j].float()
                nudge = self.kappa * m * (obs - G)
            else:
                nudge = torch.zeros(N)
            # RK4
            k1 = rhs(G, X, Z, q1, q2, t, nudge)
            s2 = [v + 0.5 * DT * d for v, d in zip((G, X, Z, q1, q2), k1)]
            k2 = rhs(*s2, t + 0.5 * DT, nudge)
            s3 = [v + 0.5 * DT * d for v, d in zip((G, X, Z, q1, q2), k2)]
            k3 = rhs(*s3, t + 0.5 * DT, nudge)
            s4 = [v + DT * d for v, d in zip((G, X, Z, q1, q2), k3)]
            k4 = rhs(*s4, t + DT, nudge)
            G, X, Z, q1, q2 = [v + DT / 6 * (a + 2 * b + 2 * c + d)
                               for v, a, b, c, d in zip((G, X, Z, q1, q2), k1, k2, k3, k4)]
            X = torch.clamp(X, min=0.0); Z = torch.clamp(Z, min=0.0)
        fut = torch.stack(out_future, 1)            # [N,24]
        if return_states:
            return fut, torch.stack(out_hist, 1), torch.stack(states, 1)
        return fut
