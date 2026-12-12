"""Phase 3 physiology-only model (no neural network).

physio_pop  (S1, S3): population parameters fitted on training persons (all 11 parameters global). Basal glucose
            per window = w*Gb_pop + (1-w)*q10(history) (past-only), w learned.
physio_pers (S2, S3p): starting from the population fit of the person's outer fold, the PERSON_PARAMS are refitted
            per person on that person's context windows (day < 3) with an L2 prior to the population values;
            evaluated on that person's windows with day >= 3.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dataset import ROOT, load, scenario_s1  # noqa: E402
from experiment_log import log, save_preds, set_threads  # noqa: E402
from physiology import DEFAULTS, PARAMS, PERSON_PARAMS, PhysioSim, meal_events, squash, unsquash  # noqa: E402

CLIP = (40.0, 400.0)
ITERS_POP, ITERS_PERS, LR = 250, 120, 0.05
PRIOR = 0.05


class PopModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.raw = torch.nn.ParameterDict({k: torch.nn.Parameter(torch.tensor(unsquash(k, DEFAULTS[k]))) for k in PARAMS})
        self.wb = torch.nn.Parameter(torch.tensor(0.0))
        self.sim = PhysioSim()

    def params(self, N, hist_g, raw_override=None):
        raw = raw_override or self.raw
        P = {k: squash(k, raw[k]).expand(N) if raw[k].dim() == 0 else squash(k, raw[k]) for k in PARAMS}
        q10 = torch.quantile(hist_g, 0.1, dim=1)
        wb = torch.sigmoid(self.wb)
        P["Gb"] = wb * P["Gb"] + (1 - wb) * q10
        return P

    def forward(self, d, raw_override=None):
        P = self.params(d["hg"].shape[0], d["hg"], raw_override)
        return self.sim(P, d["hg"], d["hm"], d["ev"], d["evm"])


def tensors(w, ds):
    ev, evm = meal_events(w.meta, ds, ROOT)
    return dict(hg=torch.tensor(w.hist_g), hm=torch.tensor(~np.isnan(w.hist_g)), ev=torch.tensor(ev),
                evm=torch.tensor(evm), y=torch.tensor(np.nan_to_num(w.tgt_g)), m=torch.tensor(w.tgt_mask).float())


def sub(d, idx):
    idx = torch.as_tensor(idx)
    return {k: v[idx] for k, v in d.items()}


def mse(p, d):
    return (((p - d["y"]) ** 2) * d["m"]).sum() / d["m"].sum()


def fit_pop(d, iters=ITERS_POP):
    torch.manual_seed(0)
    model = PopModel()
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for it in range(iters):
        opt.zero_grad()
        loss = mse(model(d), d)
        loss.backward()
        opt.step()
    return model, float(loss.detach()) ** 0.5


def fit_person(model, d_ctx, iters=ITERS_PERS):
    base = {k: v.detach().clone() for k, v in model.raw.items()}
    raw = {k: (torch.nn.Parameter(base[k].clone()) if k in PERSON_PARAMS else base[k]) for k in PARAMS}
    opt = torch.optim.Adam([raw[k] for k in PERSON_PARAMS], lr=LR)
    for it in range(iters):
        opt.zero_grad()
        loss = mse(model(d_ctx, raw), d_ctx) + PRIOR * sum(((raw[k] - base[k]) ** 2) for k in PERSON_PARAMS) * 100
        loss.backward()
        opt.step()
    return {k: v.detach() for k, v in raw.items()}


def predict(model, d, raw=None):
    with torch.no_grad():
        return np.clip(model(d, raw).numpy(), *CLIP)


def personalise(model, w, d, test_idx, out):
    meta = w.meta
    for sid in meta.sid.iloc[test_idx].unique():
        rows = np.flatnonzero(meta.sid.to_numpy() == sid)
        ctx = rows[meta.day.to_numpy()[rows] < 3]
        ev_rows = rows[meta.day.to_numpy()[rows] >= 3]
        if len(ev_rows) == 0:
            continue
        raw = fit_person(model, sub(d, ctx)) if len(ctx) >= 2 else None
        out[ev_rows] = predict(model, sub(d, ev_rows), raw)


def rm60(P, w):
    i = 11
    ok = w.tgt_mask[:, i] & ~np.isnan(P[:, i])
    return float(np.sqrt(np.mean((P[ok, i] - w.tgt_g[ok, i]) ** 2)))


def main():
    set_threads()
    w, wb = load("cgmacros"), load("bigideas")
    d, db = tensors(w, "cgmacros"), tensors(wb, "bigideas")
    t0, c0 = time.time(), time.process_time()
    P1 = np.full_like(w.tgt_g, np.nan); P2 = np.full_like(w.tgt_g, np.nan)
    fit_info = []
    for k in range(5):
        itr, ite = scenario_s1(w, k)
        model, tr_rmse = fit_pop(sub(d, itr))
        P1[ite] = predict(model, sub(d, ite))
        personalise(model, w, d, ite, P2)
        fit_info.append(dict(fold=k, train_rmse=round(tr_rmse, 2),
                             params={kk: round(float(squash(kk, model.raw[kk])), 6) for kk in PARAMS},
                             wb=round(float(torch.sigmoid(model.wb)), 3)))
        print(f"fold {k}: train RMSE {tr_rmse:.2f}  ({time.time() - t0:.0f}s)", flush=True)
    save_preds("physio_pop", "S1", P1, dict(fit=fit_info))
    save_preds("physio_pers", "S2", P2)
    model, tr_rmse = fit_pop(d)
    P3 = predict(model, db)
    P3p = np.full_like(wb.tgt_g, np.nan)
    personalise(model, wb, db, np.arange(len(wb)), P3p)
    save_preds("physio_pop", "S3", P3); save_preds("physio_pers", "S3p", P3p)
    res = dict(S1=rm60(P1, w), S2_pers_evaldays=rm60(P2, w), S3=rm60(P3, wb), S3p_evaldays=rm60(P3p, wb))
    log("F3-physiology", 3, "src/baselines/run_physiology.py", dict(iters_pop=ITERS_POP, iters_pers=ITERS_PERS, lr=LR, prior=PRIOR),
        0, time.time() - t0, time.process_time() - c0, {k: round(v, 2) for k, v in res.items()}, str(fit_info)[:1500])
    print(res)


if __name__ == "__main__":
    main()
