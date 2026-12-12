"""Resume-safe job queue for run_experiments.py. Skips jobs whose output exists; respects a thread budget and free memory."""
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REV = Path(__file__).resolve().parents[1]
PY = sys.executable
COMMON = ["--repo", str(REV), "--processed", str(REV / "data/processed"),
          "--archive", str(REV / "data/shanghai_v5.zip"), "--run", str(REV / "run")]
PREDS = REV / "run/preds"
LOGS = REV / "logs/jobs"
BUDGET = int(os.environ.get("JOB_THREADS", "26"))
MIN_FREE_GB = 2.5


def free_gb():
    class M(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = M()
    m.dwLength = ctypes.sizeof(M)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / 1e9


def jobs():
    out = []
    for k in range(5):
        for arm in ("base", "raw"):
            out.append((f"tab_cat_{arm}_f{k}", ["tabular", "--learner", "cat", "--arm", arm, "--fold", str(k)], 2, []))
    for arm in ("A0", "A4", "A1", "A2", "A3"):
        for k in range(5):
            out.append((f"hyb_{arm}_f{k}", ["hybrid", "--arm", arm, "--fold", str(k)], 1, []))
    for k in range(5):
        for arm in ("base", "raw", "pk", "act"):
            out.append((f"tab_xgb_{arm}_f{k}", ["tabular", "--learner", "xgb", "--arm", arm, "--fold", str(k)], 1, []))
            out.append((f"tab_ridge_{arm}_f{k}", ["tabular", "--learner", "ridge", "--arm", arm, "--fold", str(k)], 1, []))
    for arm in ("pk067", "pk150"):
        for k in range(5):
            out.append((f"hyb_{arm}_f{k}", ["hybrid", "--arm", arm, "--fold", str(k)], 1, [f"hyb_A4_f{k}"]))
    return out


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    pending = [j for j in jobs() if not (PREDS / f"{j[0]}.npz").exists()]
    running, failed, done = {}, [], []
    status = REV / "logs/runner_status.json"
    while pending or running:
        for name, (proc, thr, t0) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                del running[name]
                (done if rc == 0 and (PREDS / f"{name}.npz").exists() else failed).append(
                    dict(name=name, rc=rc, minutes=round((time.time() - t0) / 60, 1)))
        used = sum(t for _, t, _ in running.values())
        for job in list(pending):
            name, args, thr, deps = job
            if any(d in [f["name"] for f in failed] for d in deps):
                pending.remove(job)
                failed.append(dict(name=name, rc="dependency"))
                continue
            if not all((PREDS / f"{d}.npz").exists() for d in deps):
                continue
            if used + thr > BUDGET or free_gb() < MIN_FREE_GB:
                break
            log = open(LOGS / f"{name}.log", "w", encoding="utf-8")
            proc = subprocess.Popen([PY, str(REV / "analysis/run_experiments.py"), *COMMON, *args, "--threads", str(thr)],
                                    stdout=log, stderr=subprocess.STDOUT, env=env, cwd=str(REV),
                                    creationflags=0x08000000)
            running[name] = (proc, thr, time.time())
            used += thr
            pending.remove(job)
            time.sleep(2)
        status.write_text(json.dumps(dict(updated=dt.datetime.now().isoformat(timespec="seconds"),
                                          running=sorted(running), pending=[j[0] for j in pending],
                                          done=done, failed=failed, free_gb=round(free_gb(), 1)), indent=1))
        time.sleep(20)
    print("finished", len(done), "failed", len(failed), flush=True)


if __name__ == "__main__":
    main()
