"""Phase 4: physics-informed, hypernetwork-personalised neural ODE (and ablation / competitor variants).

  params_person = global_raw + HyperNet(static person features, [context-days summary])   -> PhysioSim params
  dG/dt         = physics(G, X, Z, Q, Ra; params_person) + corr_phi(G, X, Z, Q2, Ra, t, ctx_window; FiLM from HyperNet)
Losses (PINN-style, book ch. 5):
  data      masked MSE of the 24-point future curve
  ode_res   mean squared neural correction = squared residual between hybrid dynamics and the physical ODE
  basal     correction at the basal fixed point (G=Gb, X=Z=Q=0) must vanish -> return to basal glucose
  range     soft penalty outside 40-400 mg/dL
Context dropout: the context-days summary is dropped with prob. p_drop during training, so one model serves both
cold start (S1, N=0) and personalisation (S2, N>0).

Variants:
  full          as above
  no_physloss   lambda_ode = lambda_basal = 0
  no_corr       correction disabled (hypernetwork-parametrised ODE only)
  no_hyper      no hypernetwork: global parameters, correction without FiLM
  no_static     hypernetwork without static person features (context summary only)
  no_activity   window context without HR / activity
  hba1c         static features + HbA1c (flagged experiment; clinical label leakage risk)
  neural_ode    physics-free equivalent: same hypernetwork + neural ODE, physical terms removed
                (dG/dt = corr(G, t, window context)); no physics losses
  ctxmod        re-implementation of the context-modulated physics-guided residual neural ODE
                (10.1109/jiot.2026.3729825, from its abstract): parameters perturbed by a network of the WINDOW
                context (no person features / context days), gated residual correction, no hypernetwork.
"""
from __future__ import annotations

import copy
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from physiology import PARAMS, PERSON_PARAMS, DEFAULTS, PhysioSim, squash, unsquash

CLIP = (40.0, 400.0)


# ----------------------------------------------------------------------------- feature builders
def window_ctx(w, use_activity=True, use_hr=None):
    """Per-window context. HR and activity are controlled separately: S3 keeps HR (shared feature set, plan §S3)
    but drops activity (Fitbit kcal vs E4 ENMO not comparable). use_hr defaults to use_activity (ablation
    'no_activity' removes both wearable inputs)."""
    use_hr = use_activity if use_hr is None else use_hr
    m = w.meta
    with np.errstate(all="ignore"):
        cols = {
            "carbs": m.carbs.fillna(0), "fat": m.fat.fillna(0), "protein": m.protein.fillna(0), "fiber": m.fiber.fillna(0),
            "kcal": m.kcal.fillna(0), "tod_sin": np.sin(2 * np.pi * m.tod_h / 24), "tod_cos": np.cos(2 * np.pi * m.tod_h / 24),
            "g0": w.hist_g[:, -1], "slope30": (w.hist_g[:, -1] - w.hist_g[:, -7]) / 30,
        }
        if use_hr:
            cols["hr30"] = np.nanmean(w.hist_hr[:, -6:], 1)
            cols["hr_miss"] = np.isnan(w.hist_hr[:, -6:]).all(1).astype(float)
        if use_activity:
            cols["act30"] = np.nansum(w.hist_act[:, -6:], 1)
    return pd.DataFrame(cols)


def person_static(w, cols):
    m = w.meta
    # explicit index: with no columns (variant no_static) the frame must still have one row per window
    return pd.DataFrame({c: (m[c].to_numpy(float) if c in m else np.full(len(m), np.nan)) for c in cols},
                        index=pd.RangeIndex(len(m)))


def context_summary(w, n_days: float):
    """Per-person summary of that person's windows with day < n_days (CGM, meals and post-meal response of
    context days are personalisation data). Returns [N_windows, F] aligned to w and an availability flag.
    Leave-one-out: a window that itself lies in the context days never sees its own outcome in its summary
    (otherwise training windows on days < n_days could read their own target through c_rise etc.; evaluation
    windows (day >= n_days) are unaffected)."""
    m = w.meta
    sid_a, day_a = m.sid.to_numpy(), m.day.to_numpy()
    carbs_a = m.carbs.to_numpy(float)
    S = np.full((len(m), 7), np.nan)

    def summ(ctx):
        if len(ctx) < 2:
            return [np.nan] * 6 + [0.0]
        hg = w.hist_g[ctx]; tg = np.where(w.tgt_mask[ctx], w.tgt_g[ctx], np.nan)
        rise = np.nanmax(tg, 1) - hg[:, -1]
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return [np.nanmean(hg), np.nanstd(hg), np.nanpercentile(hg, 10), np.nanmean(rise),
                    np.nanmean(rise / np.maximum(carbs_a[ctx], 5)), np.nanmean(tg[:, -1] - hg[:, -1]), 1.0]

    for sid in np.unique(sid_a):
        rows = np.flatnonzero(sid_a == sid)
        ctx = rows[day_a[rows] < n_days]
        full = summ(ctx)
        for i in rows:
            S[i] = summ(ctx[ctx != i]) if i in ctx else full
    return pd.DataFrame(S, columns=["c_mean", "c_sd", "c_p10", "c_rise", "c_rise_per_carb", "c_end_delta", "c_avail"])


class Scaler:
    def fit(self, df):
        self.med = df.median(); f = df.fillna(self.med).fillna(0)
        self.mu, self.sd = f.mean(), f.std().replace(0, 1).fillna(1)
        return self

    def __call__(self, df):
        return torch.tensor(((df.fillna(self.med).fillna(0) - self.mu) / self.sd).to_numpy(np.float32))


# ----------------------------------------------------------------------------- model
class HybridModel(nn.Module):
    def __init__(self, d_static, d_ctxsum, d_win, cfg, variant="full"):
        super().__init__()
        self.variant, self.cfg = variant, cfg
        h = cfg["hidden"]
        self.raw = nn.ParameterDict({k: nn.Parameter(torch.tensor(unsquash(k, DEFAULTS[k]))) for k in PARAMS})
        self.wb = nn.Parameter(torch.tensor(0.0))          # blend population/person Gb with history q10
        self.use_hyper = variant not in ("no_hyper",)
        self.use_corr = variant != "no_corr"
        d_hyper_in = d_win if variant == "ctxmod" else d_static + d_ctxsum
        if self.use_hyper:
            self.hyper = nn.Sequential(nn.Linear(d_hyper_in, h), nn.GELU(), nn.Linear(h, h), nn.GELU())
            self.h_par = nn.Linear(h, len(PERSON_PARAMS))
            self.h_film = nn.Linear(h, 2 * h) if variant != "ctxmod" else None
            for lin in (self.h_par,) + ((self.h_film,) if self.h_film is not None else ()):
                nn.init.zeros_(lin.weight); nn.init.zeros_(lin.bias)   # start at global parameters
        if self.use_corr:
            self.c_in = nn.Linear(5 + 1 + d_win, h)
            self.c_out = nn.Sequential(nn.GELU(), nn.Linear(h, h), nn.GELU(), nn.Linear(h, 1))
            nn.init.zeros_(self.c_out[-1].weight); nn.init.zeros_(self.c_out[-1].bias)
            if variant == "ctxmod":
                self.gate = nn.Linear(d_win, 1)
        self.sim = PhysioSim(kappa=cfg.get("kappa", 0.2), physics=(variant != "neural_ode"))
        self.cmax = cfg.get("cmax", 3.0)                   # max |correction| mg/dL/min

    def person_params(self, xs, xc, xw, hist_g):
        N = hist_g.shape[0]
        raw = {k: self.raw[k].expand(N) for k in PARAMS}
        film = None
        if self.use_hyper:
            z = self.hyper(xw if self.variant == "ctxmod" else torch.cat([xs, xc], -1))
            dp = self.h_par(z) * self.cfg.get("hyper_scale", 1.0)
            for i, k in enumerate(PERSON_PARAMS):
                raw[k] = raw[k] + dp[:, i]
            if self.h_film is not None:
                film = self.h_film(z)
        P = {k: squash(k, raw[k]) for k in PARAMS}
        q10 = torch.quantile(hist_g, 0.1, dim=1)
        wb = torch.sigmoid(self.wb)
        P["Gb"] = wb * P["Gb"] + (1 - wb) * q10
        return P, film

    def make_corr(self, xw, film):
        if not self.use_corr:
            return None, None
        store = {"sq": [], "n": 0}

        def corr(G, X, Z, Q2, Ra, t, ctx):
            tt = torch.full_like(G, t / 120.0)
            inp = torch.stack([(G - 120) / 40, X * 100, Z * 100, Q2 / 50, Ra, tt], -1)
            hdn = self.c_in(torch.cat([inp, xw], -1))
            if film is not None:
                gma, bta = film.chunk(2, -1)
                hdn = hdn * (1 + gma) + bta
            c = self.cmax * torch.tanh(self.c_out(hdn).squeeze(-1))
            if self.variant == "ctxmod":
                c = c * torch.sigmoid(self.gate(xw).squeeze(-1))
            store["sq"].append((c ** 2).mean()); store["n"] += 1
            return c
        return corr, store

    def forward(self, batch):
        P, film = self.person_params(batch["xs"], batch["xc"], batch["xw"], batch["hg"])
        corr, store = self.make_corr(batch["xw"], film)
        fut = self.sim(P, batch["hg"], batch["hm"], batch["ev"], batch["evm"], corr=corr)
        aux = {"P": P}
        if store is not None and store["n"]:
            aux["ode_res"] = torch.stack(store["sq"]).mean()
            # basal fixed point: correction at G=Gb, X=Z=Q=Ra=0 for t in {0, 60, 120}
            zero = torch.zeros_like(P["Gb"])
            aux["basal"] = torch.stack([corr(P["Gb"], zero, zero, zero, zero, t, None) ** 2 for t in (0.0, 60.0, 120.0)]).mean()
        return fut, aux


# ----------------------------------------------------------------------------- training
def loss_fn(fut, aux, b, cfg, variant):
    m = b["m"]
    data = (((fut - b["y"]) ** 2) * m).sum() / m.sum().clamp(min=1)
    total = data
    if "ode_res" in aux and variant not in ("no_physloss", "neural_ode"):
        total = total + cfg["lam_ode"] * aux["ode_res"] * 100 + cfg["lam_basal"] * aux["basal"] * 100
    total = total + 0.01 * (torch.relu(40 - fut) ** 2 + torch.relu(fut - 400) ** 2).mean()
    return total, data


def to_batch(T, idx):
    return {k: v[idx] for k, v in T.items()}


def train_model(model, Ttr, Tva, cfg, seed, max_epochs=60, patience=8, p_drop=0.5, log_every=0):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg.get("wd", 0.0))
    n = Ttr["hg"].shape[0]
    g = torch.Generator().manual_seed(seed)
    best, best_state, wait, ep = np.inf, None, 0, 0
    for ep in range(max_epochs):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, cfg["batch"]):
            b = to_batch(Ttr, perm[i:i + cfg["batch"]])
            if p_drop > 0:  # context dropout -> cold-start robustness
                drop = (torch.rand(b["xc"].shape[0], generator=g) < p_drop).float()[:, None]
                b["xc"] = b["xc"] * (1 - drop) + b["xc_cold"] * drop
            opt.zero_grad()
            fut, aux = model(b)
            loss, _ = loss_fn(fut, aux, b, cfg, model.variant)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        vl = evaluate(model, Tva, cold=cfg.get("val_cold", True))
        if log_every and ep % log_every == 0:
            print(f"   ep {ep} val_rmse {vl:.2f}", flush=True)
        if vl < best - 1e-3:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


@torch.no_grad()
def predict(model, T, cold=True, bs=512):
    model.eval()
    out = []
    n = T["hg"].shape[0]
    for i in range(0, n, bs):
        b = to_batch(T, torch.arange(i, min(n, i + bs)))
        if cold:
            b["xc"] = b["xc_cold"]
        out.append(model(b)[0])
    return torch.clamp(torch.cat(out), *CLIP).numpy()


def evaluate(model, T, cold=True):
    p = predict(model, T, cold=cold)
    m = T["m"].numpy().astype(bool)
    return float(np.sqrt(np.mean(((p - T["y"].numpy()) ** 2)[m])))


@torch.no_grad()
def person_parameters(model, T, cold=True):
    model.eval()
    b = dict(T)
    if cold:
        b["xc"] = b["xc_cold"]
    P, _ = model.person_params(b["xs"], b["xc"], b["xw"], b["hg"])
    return {k: v.numpy() for k, v in P.items()}
