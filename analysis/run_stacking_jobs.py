"""Resume-safe job queue for the stacking stage of run_experiments.py. Skips jobs whose output exists; respects a thread budget and free memory."""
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
BUDGET = int(os.environ.get("JOB_THREADS", "6"))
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
    for arm in ("A4", "A0"):
        for k in range(5):
            for j in range(4):
                out.append((f"cf_{arm}_f{k}_p{j}", ["crossfit", "--arm", arm, "--fold", str(k), "--part", str(j)], 1,
                            [f"hyb_{arm}_f{k}"]))
    for k in range(5):
        for learner, arms, thr in (("xgb", ("stack_A4", "stack_A0raw", "stack_A0"), 1), ("cat", ("stack_A4", "stack_A0"), 2)):
            for arm in arms:
                hyb = "A4" if arm == "stack_A4" else "A0"
                out.append((f"tab_{learner}_{arm}_f{k}", ["tabular", "--learner", learner, "--arm", arm, "--fold", str(k)],
                            thr, [f"cf_{hyb}_f{k}_p{j}" for j in range(4)]))
    return out


def done_path(name):
    return (REV / "run/stack" / f"{name}.npz") if name.startswith("cf_") else (PREDS / f"{name}.npz")


def main():
    LOGS.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1")
    pending = [j for j in jobs() if not done_path(j[0]).exists()]
    running, failed, done = {}, [], []
    status = REV / "logs/runner_stack_status.json"
    while pending or running:
        for name, (proc, thr, t0) in list(running.items()):
            rc = proc.poll()
            if rc is not None:
                del running[name]
                (done if rc == 0 and done_path(name).exists() else failed).append(
                    dict(name=name, rc=rc, minutes=round((time.time() - t0) / 60, 1)))
        used = sum(t for _, t, _ in running.values())
        for job in list(pending):
            name, args, thr, deps = job
            if any(d in [f["name"] for f in failed] for d in deps):
                pending.remove(job)
                failed.append(dict(name=name, rc="dependency"))
                continue
            if not all(done_path(d).exists() for d in deps):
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
