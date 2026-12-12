"""Window dataset loading, scenario splits and feature construction (train-fold-only normalisation)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data/processed"
STEP, NH, NT = 5, 37, 24
MACROS = ["kcal", "carbs", "protein", "fat", "fiber"]
STATIC = ["Age", "BMI", "sex_m"]


@dataclass
class Windows:
    meta: pd.DataFrame
    hist_g: np.ndarray
    hist_hr: np.ndarray
    hist_act: np.ndarray
    tgt_g: np.ndarray
    tgt_mask: np.ndarray

    def subset(self, idx):
        idx = np.asarray(idx)
        return Windows(self.meta.iloc[idx].reset_index(drop=True), self.hist_g[idx], self.hist_hr[idx],
                       self.hist_act[idx], self.tgt_g[idx], self.tgt_mask[idx])

    def __len__(self):
        return len(self.meta)


def load(ds: str = "cgmacros", eligible_only: bool = True, sensor: str = "primary", rule: str = "primary") -> Windows:
    """ds: 'cgmacros', 'bigideas', or a sensitivity window set ('cgmacros_m0', 'cgmacros_m60').
    sensor='libre' (CGMacros secondary sensor, sensitivity §8.1): history = native Libre readings (inside-gap
    filled as in prep) with the last native reading <= t0 carried forward to t0 (at most 10 min old; past only);
    meta['libre_delta'] = minutes since that reading. Targets are the native Libre readings (every 15 min).
    rule='incl_future' (sensitivity §8.5): windows with another meal within 120 min are kept (no future-meal input)."""
    meta = pd.read_parquet(PROC / f"{ds}_windows.parquet")
    a = np.load(PROC / f"{ds}_windows.npz")
    meta = meta.copy()
    if sensor == "libre":
        hg = a["hist_g_alt"].astype(float).copy()
        hm = a["hist_mask_alt"].astype(bool)
        last_obs = np.where(hm.any(1), hm.shape[1] - 1 - np.argmax(hm[:, ::-1], 1), -1)
        delta = (hm.shape[1] - 1 - last_obs) * STEP
        for i in np.flatnonzero((delta > 0) & (delta <= 10) & (last_obs >= 0)):
            hg[i, last_obs[i] + 1:] = hg[i, last_obs[i]]
        first_obs = np.argmax(hm, 1)            # leading <= 10 min before the first in-history reading
        for i in np.flatnonzero(hm.any(1) & (first_obs > 0) & (first_obs <= 2)):
            hg[i, :first_obs[i]] = hg[i, first_obs[i]]
        tg, tm = a["tgt_g_alt"], a["tgt_mask_alt"]
        meta["libre_delta"] = np.where(last_obs >= 0, delta, np.nan)
        meta["g0"] = hg[:, -1]
        elig = ((meta.libre_delta <= 10) & ~np.isnan(hg).any(1) & (meta.alt_hist_obs_frac >= 0.8 / 3)
                & ~meta.qc_bad & ~meta.future_meal_within_120 & (tm.sum(1) >= 4)).to_numpy()
    else:
        hg, tg, tm = a["hist_g"], a["tgt_g"], a["tgt_mask"]
        elig = meta.eligible.to_numpy()
        if rule == "incl_future":
            elig = (meta.obs_at_t0 & meta.hist_complete & (meta.hist_obs_frac >= 0.8) & ~meta.qc_bad
                    & (meta.tgt_obs_frac >= 0.5)).to_numpy()
    if "Gender" in meta:
        meta["sex_m"] = meta.Gender.astype(str).str.upper().str.startswith("M").astype(float)
    w = Windows(meta, hg.astype(np.float32), a["hist_hr"].astype(np.float32), a["hist_act"].astype(np.float32),
                tg.astype(np.float32), tm.astype(bool))
    if eligible_only:
        w = w.subset(np.flatnonzero(elig))
    return w


def folds() -> dict[str, int]:
    return json.loads((ROOT / "configs/folds_cgmacros.json").read_text())


def inner_split(train_sids: list[str], frac: float = 0.2, seed: int = 0) -> tuple[list[str], list[str]]:
    """Person-level inner validation split for tuning (never touches the outer test fold)."""
    rng = np.random.default_rng(seed)
    s = np.array(sorted(train_sids))
    rng.shuffle(s)
    k = max(1, int(round(frac * len(s))))
    return sorted(s[k:]), sorted(s[:k])


def scenario_s1(w: Windows, k: int):
    f = folds()
    test = w.meta.sid.map(f).to_numpy() == k
    return np.flatnonzero(~test), np.flatnonzero(test)


# ----------------------------------------------------------------------------- tabular features
def tabular(w: Windows, use_activity: bool = True, use_static: bool = True,
            static_cols: tuple = tuple(STATIC), cgm_only: bool = False) -> pd.DataFrame:
    """Lagged glucose + summaries + macros + time-of-day. Only data at times <= t0."""
    g = w.hist_g
    X = {f"g_lag{(NH - 1 - j) * STEP}": g[:, j] for j in range(NH)}  # g_lag0 = value at t0
    X["g_slope15"] = (g[:, -1] - g[:, -4]) / 15
    X["g_slope30"] = (g[:, -1] - g[:, -7]) / 30
    X["g_mean180"] = g.mean(1); X["g_std180"] = g.std(1); X["g_min180"] = g.min(1); X["g_max180"] = g.max(1)
    if cgm_only:
        return pd.DataFrame(X)
    hr = w.hist_hr
    with np.errstate(all="ignore"):
        X["hr_last30"] = np.nanmean(hr[:, -6:], 1); X["hr_mean180"] = np.nanmean(hr, 1)
        if use_activity:
            act = w.hist_act
            X["act_last30"] = np.nansum(act[:, -6:], 1); X["act_sum180"] = np.nansum(act, 1)
            X["act_missing"] = np.isnan(act).mean(1)
    m = w.meta
    for c in MACROS:
        X[c] = m[c].to_numpy(float)
        X[f"{c}_missing"] = m[c].isna().to_numpy(float)
    X["tod_sin"] = np.sin(2 * np.pi * m.tod_h / 24); X["tod_cos"] = np.cos(2 * np.pi * m.tod_h / 24)
    X["min_since_prev_meal"] = np.minimum(m.min_since_prev_meal.to_numpy(float), 24 * 60)
    X["carbs_prev6h"] = m.carbs_prev6h.to_numpy(float)
    if use_static:
        for c in static_cols:
            X[c] = m[c].to_numpy(float) if c in m else np.full(len(m), np.nan)
    return pd.DataFrame(X)


class Standardizer:
    """Fit on training rows only; NaNs filled with training medians (+ indicator columns kept separately)."""

    def fit(self, X: pd.DataFrame):
        self.med = X.median(numeric_only=True)
        Xf = X.fillna(self.med)
        self.mu, self.sd = Xf.mean(), Xf.std().replace(0, 1).fillna(1)
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return ((X.fillna(self.med) - self.mu) / self.sd).to_numpy(np.float32)


def sequences(w: Windows, use_activity: bool = True):
    """[N, 37, C] input sequences: glucose, HR, activity (+ missing flags). NaNs -> 0 after train standardisation."""
    ch = [w.hist_g, w.hist_hr] + ([w.hist_act] if use_activity else [])
    x = np.stack(ch, -1)
    miss = np.isnan(x[..., 1:]).astype(np.float32)
    return x, miss
