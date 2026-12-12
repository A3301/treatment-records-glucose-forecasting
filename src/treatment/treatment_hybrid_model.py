"""treatment-aware model: the base hybrid hybrid (Bergman-type core + neural correction + hypernetwork) extended with
  * exogenous plasma insulin I_ext(t) (mU/L, insulin_pk; precomputed on a 1.25-min grid from doses <= t0 + 15):
        dX/dt = -p2 * (X - Z - s_ext * I_ext(t))          s_ext person-specific (hypernetwork), 1/min per mU/L
  * alpha-glucosidase inhibitor taken with a meal: that meal's gut rate ka is multiplied by r_agi in (0.2, 1]
  * I_ext(t) as an extra input of the neural correction.
Everything else (meal absorption, latent endogenous insulin Z, observer, losses, context dropout) is the base hybrid's
(src/physiology.py, src/model_hybrid.py).

Variants
  full        insulin + AGI + correction + hypernetwork
  no_insulin  H5 twin: identical model, exogenous insulin and drug inputs removed (data-side, see run_treatment_hybrid.Builder)
  neural_ode  physics-free: dG/dt = corr(G, I_ext, t, ctx) (insulin features and I_ext to the network)
  no_agi      AGI factor removed
  no_hyper    global parameters, no FiLM
  no_macro    meal macros removed from physics and context (CGM + insulin only)
  physio_ins  insulin-aware physiology only: global parameters, no correction, no hypernetwork
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from physiology import DEFAULTS, DT, HIST, HOR, PARAMS, STEP, squash as squash1, unsquash as unsquash1  # noqa: E402

EXTRA_BOUNDS = {"s_ext": (1e-5, 3e-3), "r_agi": (0.2, 1.0)}
EXTRA_LOG = {"s_ext"}
EXTRA_DEFAULTS = {"s_ext": 2e-4, "r_agi": 0.7}
PARAMS2 = PARAMS + list(EXTRA_BOUNDS)
PERSON_PARAMS2 = ["Gb", "p1", "p2", "sigma", "kabs", "f_ra", "s_ext"]
I_SCALE = 50.0      # mU/L scaling of I_ext for the correction network


def squash(name, raw):
    if name not in EXTRA_BOUNDS:
        return squash1(name, raw)
    lo, hi = EXTRA_BOUNDS[name]
    s = torch.sigmoid(raw)
    if name in EXTRA_LOG:
        return torch.exp(math.log(lo) + s * (math.log(hi) - math.log(lo)))
    return lo + s * (hi - lo)


def unsquash(name, val):
    if name not in EXTRA_BOUNDS:
        return unsquash1(name, val)
    lo, hi = EXTRA_BOUNDS[name]
    s = (math.log(val) - math.log(lo)) / (math.log(hi) - math.log(lo)) if name in EXTRA_LOG else (val - lo) / (hi - lo)
    s = min(max(s, 1e-4), 1 - 1e-4)
    return math.log(s / (1 - s))


def default(name):
    return EXTRA_DEFAULTS[name] if name in EXTRA_DEFAULTS else DEFAULTS[name]


class PhysioSimM2(nn.Module):
    def __init__(self, kappa=0.2, physics=True):
        super().__init__()
        self.kappa, self.physics = kappa, physics

    def forward(self, P, hist_g, hist_mask, meals, meal_mask, exo, agi, corr=None):
        N = hist_g.shape[0]
        ev_t = meals[..., 0]
        carbs, fat, pro, fib = meals[..., 1], meals[..., 2], meals[..., 3], meals[..., 4]
        D = (carbs + P["b_pro"][:, None] * pro) * meal_mask
        ka = P["kabs"][:, None] / (1 + P["a_fat"][:, None] * fat + P["a_pro"][:, None] * pro + P["a_fib"][:, None] * fib)
        ka = ka * (1 - (1 - P["r_agi"][:, None]) * agi)
        K = meals.shape[1]
        q1 = torch.zeros(N, K); q2 = torch.zeros(N, K)
        G = hist_g[:, 0].clone(); X = torch.zeros(N); Z = torch.zeros(N)
        n_steps = int((HIST + HOR) / DT)
        out = []

        def rhs(G, X, Z, q1, q2, t, nudge, I):
            Ra = P["f_ra"] * (ka * q2 * meal_mask).sum(1)
            dq1 = -ka * q1
            dq2 = ka * q1 - ka * q2
            dZ = -P["n"] * Z + P["sigma"] * torch.relu(G - P["Gb"])
            dX = -P["p2"] * (X - Z - P["s_ext"] * I)
            if self.physics:
                dG = -(P["p1"] + X) * G + P["p1"] * P["Gb"] + Ra + nudge
                if corr is not None:
                    dG = dG + corr(G, X, Z, q2.sum(1), Ra, I, t)
            else:
                z0 = torch.zeros_like(G)
                dG = nudge + corr(G, z0, z0, z0, z0, I, t)
            return dG, dX, dZ, dq1, dq2

        for k in range(n_steps + 1):
            t = -HIST + k * DT
            hit = (ev_t <= t) & (ev_t > t - DT) & meal_mask if k > 0 else (ev_t <= t) & meal_mask
            q1 = q1 + D * hit
            if t == 0:
                G = torch.where(hist_mask[:, -1], hist_g[:, -1], G)
            if t > 0 and (t % STEP == 0):
                out.append(G)
            if k == n_steps:
                break
            if t < 0:
                j = int((t + HIST) // STEP)
                nudge = self.kappa * hist_mask[:, j].float() * (hist_g[:, j] - G)
            else:
                nudge = torch.zeros(N)
            I0, Ih, I1 = exo[:, 2 * k], exo[:, 2 * k + 1], exo[:, 2 * k + 2]
            S = (G, X, Z, q1, q2)
            k1 = rhs(*S, t, nudge, I0)
            k2 = rhs(*[v + 0.5 * DT * d for v, d in zip(S, k1)], t + 0.5 * DT, nudge, Ih)
            k3 = rhs(*[v + 0.5 * DT * d for v, d in zip(S, k2)], t + 0.5 * DT, nudge, Ih)
            k4 = rhs(*[v + DT * d for v, d in zip(S, k3)], t + DT, nudge, I1)
            G, X, Z, q1, q2 = [v + DT / 6 * (a + 2 * b + 2 * c + d) for v, a, b, c, d in zip(S, k1, k2, k3, k4)]
            X = torch.clamp(X, min=0.0); Z = torch.clamp(Z, min=0.0)
        return torch.stack(out, 1)


class HybridM2(nn.Module):
    def __init__(self, d_static, d_ctxsum, d_win, cfg, variant="full"):
        super().__init__()
        self.variant, self.cfg = variant, cfg
        h = cfg["hidden"]
        self.raw = nn.ParameterDict({k: nn.Parameter(torch.tensor(unsquash(k, default(k)))) for k in PARAMS2})
        self.wb = nn.Parameter(torch.tensor(0.0))
        self.use_hyper = variant not in ("no_hyper", "physio_ins")
        self.use_corr = variant != "physio_ins"
        if self.use_hyper:
            self.hyper = nn.Sequential(nn.Linear(d_static + d_ctxsum, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            self.h_par = nn.Linear(h, len(PERSON_PARAMS2))
            self.h_film = nn.Linear(h, 2 * h)
            for lin in (self.h_par, self.h_film):
                nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)
        if self.use_corr:
            self.c_in = nn.Linear(6 + 1 + d_win, h)
            self.c_out = nn.Sequential(nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
            nn.init.zeros_(self.c_out[-1].weight); nn.init.zeros_(self.c_out[-1].bias)
        self.sim = PhysioSimM2(kappa=cfg.get("kappa", 0.2), physics=(variant != "neural_ode"))
        self.cmax = cfg.get("cmax", 3.0)

    def person_params(self, xs, xc, xw, hist_g):
        N = hist_g.shape[0]
        raw = {k: self.raw[k].expand(N) for k in PARAMS2}
        film = None
        if self.use_hyper:
            z = self.hyper(torch.cat([xs, xc], -1))
            dp = self.h_par(z) * self.cfg.get("hyper_scale", 1.0)
            for i, k in enumerate(PERSON_PARAMS2):
                raw[k] = raw[k] + dp[:, i]
            film = self.h_film(z)
        P = {k: squash(k, raw[k]) for k in PARAMS2}
        q10 = torch.quantile(hist_g, 0.1, dim=1)
        wb = torch.sigmoid(self.wb)
        P["Gb"] = wb * P["Gb"] + (1 - wb) * q10
        return P, film

    def make_corr(self, xw, film):
        if not self.use_corr:
            return None, None
        store = {"sq": [], "n": 0}

        def corr(G, X, Z, Q2, Ra, I, t):
            tt = torch.full_like(G, t / 120.0)
            inp = torch.stack([(G - 120) / 40, X * 100, Z * 100, Q2 / 50, Ra, I / I_SCALE, tt], -1)
            hdn = self.c_in(torch.cat([inp, xw], -1))
            if film is not None:
                gma, bta = film.chunk(2, -1)
                hdn = hdn * (1 + gma) + bta
            c = self.cmax * torch.tanh(self.c_out(hdn).squeeze(-1))
            store["sq"].append((c ** 2).mean()); store["n"] += 1
            return c
        return corr, store

    def forward(self, b):
        P, film = self.person_params(b["xs"], b["xc"], b["xw"], b["hg"])
        corr, store = self.make_corr(b["xw"], film)
        fut = self.sim(P, b["hg"], b["hm"], b["ev"], b["evm"], b["exo"], b["agi"], corr=corr)
        aux = {"P": P}
        if store is not None and store["n"]:
            aux["ode_res"] = torch.stack(store["sq"]).mean()
            zero = torch.zeros_like(P["Gb"])
            aux["basal"] = torch.stack([corr(P["Gb"], zero, zero, zero, zero, zero, t) ** 2
                                        for t in (0.0, 60.0, 120.0)]).mean()
        return fut, aux
