"""Experiment bookkeeping: prediction files and experiments/log.csv."""
from __future__ import annotations

import csv
import datetime as dt
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / "results/preds"
PRED.mkdir(parents=True, exist_ok=True)
LOG = ROOT / "experiments/log.csv"
FIELDS = ["date", "experiment_id", "phase", "script", "config", "seed", "wall_s", "cpu_s", "metrics", "notes"]


def save_preds(model: str, scenario: str, pred: np.ndarray, extra: dict | None = None):
    np.savez_compressed(PRED / f"{model}__{scenario}.npz", pred=pred.astype(np.float32),
                        extra=json.dumps(extra or {}, default=str))


def load_preds(model: str, scenario: str) -> np.ndarray:
    return np.load(PRED / f"{model}__{scenario}.npz")["pred"]


def log(experiment_id: str, phase: int, script: str, config, seed, wall_s, cpu_s, metrics, notes=""):
    new = not LOG.exists()
    with LOG.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerow(dict(date=dt.date.today().isoformat(), experiment_id=experiment_id, phase=phase, script=script,
                        config=json.dumps(config, default=str) if not isinstance(config, str) else config,
                        seed=seed, wall_s=round(wall_s, 1), cpu_s=round(cpu_s, 1),
                        metrics=json.dumps(metrics, default=str) if not isinstance(metrics, str) else metrics,
                        notes=notes))


def set_threads(n: int | None = None):
    n = n or int(os.environ.get("BIOMED_THREADS", max(1, (os.cpu_count() or 4) - 1)))
    os.environ.setdefault("OMP_NUM_THREADS", str(n))
    try:
        import torch
        torch.set_num_threads(n)
    except Exception:  # noqa: BLE001
        pass
    return n
