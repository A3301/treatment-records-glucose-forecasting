from argparse import ArgumentParser
from pathlib import Path
from types import SimpleNamespace
import json

import joblib
import numpy as np
import pandas as pd

# FeatureEngine is needed to load the locally generated joblib data.
from m2_followup import FeatureEngine, setup
from m2_models import collect, contrast


parser = ArgumentParser(description="Aggregate the post hoc regimen contrasts from five local test folds.")
parser.add_argument("--repo", required=True, type=Path, help="Historical code directory")
parser.add_argument("--scratch", required=True, type=Path, help="Follow-up run directory's data/processed")
parser.add_argument("--events", required=True, type=Path, help="Locally regenerated ShanghaiT2DM event table")
parser.add_argument("--tabular-results", required=True, type=Path, help="Recorded or regenerated S8 aggregate table")
parser.add_argument("--output", required=True, type=Path, help="Directory for aggregate S11 outputs")
args = parser.parse_args()
repo, scratch, output = args.repo.resolve(), args.scratch.resolve(), args.output.resolve()
output.mkdir(parents=True, exist_ok=True)
_, prep, _, _ = setup(repo, scratch)
meta = joblib.load(scratch / "prepared.joblib")[0].meta
regimens = meta.person.map(prep.regimen(pd.read_parquet(args.events))).fillna("none")
errors = collect(SimpleNamespace(scratch=scratch), "tab")
manifest = pd.read_csv(args.tabular_results)


def bootstrap_input(a, b, mask):
    sel = mask & meta.person_insulin.to_numpy(bool) & np.isfinite(a)
    _, index = np.unique(meta.person.to_numpy()[sel], return_inverse=True)
    count = np.bincount(index)
    sq_a = np.bincount(index, weights=a[sel])
    sq_b = np.bincount(index, weights=b[sel])
    return count, sq_a, sq_b


def group_draw(data, rng):
    n, sa, sb = data
    ids = rng.integers(len(n), size=(10000, len(n)))
    denom = n[ids].sum(1)
    pooled = np.sqrt(sa[ids].sum(1)/denom) - np.sqrt(sb[ids].sum(1)/denom)
    equal = (np.sqrt(sa/n) - np.sqrt(sb/n))[ids].mean(1)
    return pooled, equal


rows = []
heterogeneity = []
for model in ("ridge", "xgb"):
    for arm, ref in (("raw", "base"), ("pk", "raw")):
        a = errors[f"broad__{model}__strict__{arm}"]
        b = errors[f"broad__{model}__strict__{ref}"]
        pooled = contrast(meta, meta.broad, a, b, "review", model, arm+"-"+ref, "broad")
        verify = manifest[(manifest.group == "main") & (manifest.cohort == "broad") &
                          (manifest.model == model) & (manifest.contrast == arm+"-"+ref)].iloc[0]
        assert abs(verify.delta - pooled["delta"]) < 1e-9
        by_group = {}
        for g in ("csii", "sc"):
            sel = (meta.broad & regimens.eq(g)).to_numpy()
            by_group[g] = contrast(meta, sel, a, b, "review", model, arm+"-"+ref, g)
            rows.append(by_group[g])
        if arm == "raw":
            rng = np.random.default_rng(11282026)
            pump = group_draw(bootstrap_input(a, b, (meta.broad & regimens.eq("csii")).to_numpy()), rng)
            injections = group_draw(bootstrap_input(a, b, (meta.broad & regimens.eq("sc")).to_numpy()), rng)
            for i, name, key in ((0, "window-pooled RMSE", "delta"), (1, "person-mean RMSE", "person_mean_delta")):
                heterogeneity.append({"model": model, "estimator": name,
                                      "pump_minus_injections": by_group["csii"][key] - by_group["sc"][key],
                                      "ci": np.quantile(pump[i]-injections[i], [.025,.975]).tolist()})
assert [(rows[i]["people"], rows[i]["windows"]) for i in (0,1,4,5)] == [(34,463),(24,1037),(34,463),(24,1037)]
ode = collect(SimpleNamespace(scratch=scratch), "ode")
for g in ("csii", "sc"):
    rows.append(contrast(meta, (meta.broad & regimens.eq(g)).to_numpy(), ode["physical"],
                         ode["channels"], "review", "ode", "physical-channels", g))
pd.DataFrame(rows).to_csv(output/"archived_regimen_crosscheck.csv", index=False)
print(pd.DataFrame(rows)[["model","contrast","cohort","windows","people","rmse_reference","rmse_added","delta","lo","hi","people_lower_error"]].round(4).to_string(index=False))
print(json.dumps(heterogeneity, indent=2))
(output/"archived_regimen_heterogeneity.json").write_text(json.dumps(heterogeneity, indent=2), encoding="utf-8")
