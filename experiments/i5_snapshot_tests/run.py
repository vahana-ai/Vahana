"""Idea 5, B1 and B4: record snapshots on one device and check them on another, with real pytest runs.

    python experiments/i5_snapshot_tests/run.py MODEL_DIR       (needs a CUDA torch)
"""
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(HERE, "demo")
SNAPS = os.path.join(DEMO, "__vahana_snapshots__")


def pytest(device, update=False):
    env = dict(os.environ, VAHANA_DEMO_MODEL=sys.argv[1], PYTHONPATH=os.path.join(HERE, "..", "..", "src"))
    env.pop("CI", None)
    from importlib.metadata import entry_points
    eps = entry_points()
    grp = eps.select(group="pytest11") if hasattr(eps, "select") else eps.get("pytest11", [])
    plug = [] if any(e.value.startswith("vahana.pytest_plugin") for e in grp) else ["-p", "vahana.pytest_plugin"]
    args = [sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", *plug, DEMO,
            "--vahana-device", device]
    if update:
        args.append("--vahana-update")
    r = subprocess.run(args, env=env, capture_output=True, text=True, cwd=DEMO)
    lines = re.findall(r"SNAP (\w+) temp=([\d.]+) ([\d.]+)s tokens=(\d+)", r.stdout)
    summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
    print(f"{device:4s} {'record' if update else 'check '}: {summary}  {lines}", flush=True)
    return {"device": device, "update": update, "summary": summary,
            "runs": [{"status": s, "temp": float(t), "s": float(x), "tokens": int(n)} for s, t, x, n in lines],
            "passed": r.returncode == 0}


def main():
    res = []
    shutil.rmtree(SNAPS, ignore_errors=True)
    res.append(pytest("cuda", update=True))       # B1: record on the GPU ...
    res.append(pytest("cpu"))                      # ... check on the CPU
    shutil.rmtree(SNAPS, ignore_errors=True)
    res.append(pytest("cpu", update=True))         # B1: record on the CPU (B4: the generation time) ...
    res.append(pytest("cuda"))                     # ... check on the GPU
    res.append(pytest("cpu"))                      # B4: the check time on the CPU
    gen = {r["temp"]: r["s"] for r in res[2]["runs"]}
    chk = {r["temp"]: r["s"] for r in res[4]["runs"]}
    out = {"runs": res, "b1": res[1]["passed"] and res[3]["passed"],
           "b4_ratio": {str(t): chk[t] / gen[t] for t in gen if t in chk}}
    json.dump(out, open(os.path.join(HERE, "results.json"), "w"), indent=1)
    print("B1", "PASS" if out["b1"] else "FAIL", " B4 check/generate:", out["b4_ratio"])


if __name__ == "__main__":
    main()
