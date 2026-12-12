"""Phase 3 neural baselines: GRU/LSTM, TCN, PatchTST-like Transformer (CPU, small models).

Inputs: 37-step history sequence (glucose, HR, activity + missing flags) and a context vector (meal macros,
missing indicators, time of day, previous-meal info, static features). Output: 24-point delta curve.
Tuning: 20 random configs, seed 0, early stopping on a person-level inner validation split.
Final: best config trained with seeds 0,1,2 (same inner split, early stopping); predictions averaged.
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import MACROS, inner_split, load, scenario_s1  # noqa: E402
from experiment_log import log, save_preds, set_threads  # noqa: E402

N_CONFIGS, SEEDS, MAX_EPOCHS, PATIENCE = 20, (0, 1, 2), 150, 15
CLIP = (40.0, 400.0)


# ----------------------------------------------------------------------------- features
def context_frame(w, static_cols):
    m = w.meta
    X = {}
    for c in MACROS:
        X[c] = m[c].to_numpy(float); X[f"{c}_miss"] = m[c].isna().to_numpy(float)
    X["tod_sin"] = np.sin(2 * np.pi * m.tod_h / 24); X["tod_cos"] = np.cos(2 * np.pi * m.tod_h / 24)
    X["min_prev"] = np.minimum(m.min_since_prev_meal.to_numpy(float), 1440)
    X["carbs_prev6h"] = m.carbs_prev6h.to_numpy(float)
    for c in static_cols:
        X[c] = m[c].to_numpy(float) if c in m else np.full(len(m), np.nan)
    return pd.DataFrame(X)


class Prep:
    """All statistics from training rows only."""

    def fit(self, w, use_act, static_cols):
        self.use_act, self.static_cols = use_act, static_cols
        seq = self._raw_seq(w)
        self.s_mu = np.nanmean(seq, axis=(0, 1)); self.s_sd = np.nanstd(seq, axis=(0, 1)) + 1e-6
        C = context_frame(w, static_cols)
        self.c_med = C.median(); Cf = C.fillna(self.c_med)
        self.c_mu, self.c_sd = Cf.mean(), Cf.std().replace(0, 1).fillna(1)
        d = (w.tgt_g - w.hist_g[:, -1:])[w.tgt_mask]
        self.y_sd = float(np.std(d)) + 1e-6
        return self

    def _raw_seq(self, w):
        ch = [w.hist_g, w.hist_hr] + ([w.hist_act] if self.use_act else [])
        return np.stack(ch, -1)

    def transform(self, w):
        seq = (self._raw_seq(w) - self.s_mu) / self.s_sd
        miss = np.isnan(seq[..., 1:]).astype(np.float32)
        seq = np.nan_to_num(seq)
        x = np.concatenate([seq, miss], -1).astype(np.float32)
        C = context_frame(w, self.static_cols).fillna(self.c_med)
        c = ((C - self.c_mu) / self.c_sd).to_numpy(np.float32)
        y = np.nan_to_num((w.tgt_g - w.hist_g[:, -1:]) / self.y_sd).astype(np.float32)
        return torch.tensor(x), torch.tensor(c), torch.tensor(y), torch.tensor(w.tgt_mask)


# ----------------------------------------------------------------------------- models
class Head(nn.Module):
    def __init__(self, d_seq, d_ctx, hidden, dropout):
        super().__init__()
        self.ctx = nn.Sequential(nn.Linear(d_ctx, hidden), nn.GELU())
        self.out = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_seq + hidden, hidden), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(hidden, 24))

    def forward(self, h, c):
        return self.out(torch.cat([h, self.ctx(c)], -1))


class RNNModel(nn.Module):
    def __init__(self, d_in, d_ctx, hidden, layers, dropout, cell="gru"):
        super().__init__()
        R = nn.GRU if cell == "gru" else nn.LSTM
        self.rnn = R(d_in, hidden, num_layers=layers, batch_first=True, dropout=dropout if layers > 1 else 0)
        self.head = Head(hidden, d_ctx, hidden, dropout)

    def forward(self, x, c):
        o, _ = self.rnn(x)
        return self.head(o[:, -1], c)


class TCN(nn.Module):
    def __init__(self, d_in, d_ctx, hidden, layers, dropout, kernel=3):
        super().__init__()
        blocks, ch = [], d_in
        for i in range(layers + 2):  # dilations 1,2,4,(8)
            d = 2 ** i
            blocks += [nn.ConstantPad1d(((kernel - 1) * d, 0), 0.0), nn.Conv1d(ch, hidden, kernel, dilation=d),
                       nn.GELU(), nn.Dropout(dropout)]
            ch = hidden
        self.net = nn.Sequential(*blocks)
        self.head = Head(hidden, d_ctx, hidden, dropout)

    def forward(self, x, c):
        h = self.net(x.transpose(1, 2))
        return self.head(h[:, :, -1], c)


class PatchTST(nn.Module):
    def __init__(self, d_in, d_ctx, hidden, layers, dropout, patch=6, stride=3, L=37):
        super().__init__()
        self.patch, self.stride = patch, stride
        n_p = (L - patch) // stride + 1
        self.embed = nn.Linear(patch * d_in, hidden)
        self.pos = nn.Parameter(torch.zeros(1, n_p, hidden))
        enc = nn.TransformerEncoderLayer(hidden, nhead=4, dim_feedforward=2 * hidden, dropout=dropout,
                                         batch_first=True, activation="gelu")
        self.enc = nn.TransformerEncoder(enc, num_layers=layers)
        self.head = Head(hidden * n_p, d_ctx, hidden, dropout)

    def forward(self, x, c):
        p = x.unfold(1, self.patch, self.stride)            # [B, n_p, C, patch]
        p = p.reshape(p.shape[0], p.shape[1], -1)
        h = self.enc(self.embed(p) + self.pos)
        return self.head(h.flatten(1), c)


def build(arch, d_in, d_ctx, cfg):
    if arch in ("gru", "lstm"):
        return RNNModel(d_in, d_ctx, cfg["hidden"], cfg["layers"], cfg["dropout"], cell=arch)
    if arch == "tcn":
        return TCN(d_in, d_ctx, cfg["hidden"], cfg["layers"], cfg["dropout"])
    if arch == "transformer":
        return PatchTST(d_in, d_ctx, cfg["hidden"], cfg["layers"], cfg["dropout"])


def sample_configs(rng):
    return [dict(hidden=int(rng.choice([32, 64, 128])), layers=int(rng.choice([1, 2])),
                 dropout=float(rng.choice([0.0, 0.1, 0.3])), lr=float(10 ** rng.uniform(-3.3, -2.3)),
                 wd=float(10 ** rng.uniform(-5, -3)), batch=int(rng.choice([32, 64])))
            for _ in range(N_CONFIGS)]


def masked_mse(p, y, m):
    return (((p - y) ** 2) * m).sum() / m.sum().clamp(min=1)


def train(arch, cfg, tr, va, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    x, c, y, m = tr
    model = build(arch, x.shape[-1], c.shape[-1], cfg)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    best, best_state, wait = np.inf, None, 0
    n = len(x)
    g = torch.Generator().manual_seed(seed)
    for ep in range(MAX_EPOCHS):
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, cfg["batch"]):
            b = perm[i:i + cfg["batch"]]
            opt.zero_grad()
            loss = masked_mse(model(x[b], c[b]), y[b], m[b].float())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            vl = masked_mse(model(va[0], va[1]), va[2], va[3].float()).item()
        if vl < best - 1e-5:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model, best, ep + 1


def predict(model, data, prep, w):
    model.eval()
    with torch.no_grad():
        d = model(data[0], data[1]).numpy() * prep.y_sd
    return np.clip(d + w.hist_g[:, -1:], *CLIP)


def run(arch, wtr, wte, use_act, static_cols, k):
    sids = wtr.meta.sid.to_numpy()
    tr_s, va_s = inner_split(sorted(set(sids)), seed=0)
    wi, wv = wtr.subset(np.flatnonzero(np.isin(sids, tr_s))), wtr.subset(np.flatnonzero(np.isin(sids, va_s)))
    prep = Prep().fit(wi, use_act, static_cols)
    tr, va, te = prep.transform(wi), prep.transform(wv), prep.transform(wte)
    best = (np.inf, None)
    for cfg in sample_configs(np.random.default_rng(100 + k)):
        _, vl, _ = train(arch, cfg, tr, va, seed=0)
        if vl < best[0]:
            best = (vl, cfg)
    preds, eps = [], []
    for s in SEEDS:
        model, vl, ep = train(arch, best[1], tr, va, seed=s)
        preds.append(predict(model, te, prep, wte)); eps.append(ep)
    vrmse = float(np.sqrt(best[0])) * prep.y_sd
    return np.mean(preds, 0), np.std(preds, 0).mean(), best[1], vrmse, eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--archs", nargs="*", default=["lstm", "tcn", "transformer"])
    ap.add_argument("--scenarios", nargs="*", default=["S1", "S3"])
    args = ap.parse_args()
    set_threads()
    w = load("cgmacros")
    wb = load("bigideas")
    for arch in args.archs:
        for sc in args.scenarios:
            t0, c0 = time.time(), time.process_time()
            info = []
            if sc == "S1":
                P = np.full_like(w.tgt_g, np.nan)
                for k in range(5):
                    itr, ite = scenario_s1(w, k)
                    P[ite], sstd, cfg, vr, eps = run(arch, w.subset(itr), w.subset(ite), True, ("Age", "BMI", "sex_m"), k)
                    info.append(dict(fold=k, val_rmse=round(vr, 2), seed_std=round(float(sstd), 2), cfg=cfg, epochs=eps))
                Y, M = w.tgt_g, w.tgt_mask
            else:
                P, sstd, cfg, vr, eps = run(arch, w, wb, False, ("sex_m",), 9)
                info.append(dict(val_rmse=round(vr, 2), seed_std=round(float(sstd), 2), cfg=cfg, epochs=eps))
                Y, M = wb.tgt_g, wb.tgt_mask
            save_preds(arch, sc, P, dict(info=info))
            i = 60 // 5 - 1
            rm60 = float(np.sqrt(np.mean(((P[:, i] - Y[:, i]) ** 2)[M[:, i]])))
            log(f"F3-{arch}-{sc}", 3, "src/baselines/run_neural.py", dict(arch=arch, scenario=sc, n_configs=N_CONFIGS),
                "0,1,2", time.time() - t0, time.process_time() - c0, dict(rmse60=round(rm60, 2)), str(info)[:1500])
            print(f"{arch:12s} {sc}: RMSE60={rm60:.2f} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
