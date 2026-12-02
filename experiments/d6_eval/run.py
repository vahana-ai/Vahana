"""D6: lm-evaluation-harness against `vahana serve` on the GPU and the CPU; per-question records compared.

    python experiments/d6_eval/run.py MODEL_DIR [RUNS] [OUT]   (needs a CUDA torch and lm_eval installed)

RUNS: a comma list of gpu_1, cpu_1, gpu_4 (default all three); OUT: the results file (default results.json). Another
machine's results compare with these by their per-task hashes (e.g. RUNS=gpu_1 OUT=results_h100.json).

Runs: GPU, 1 request at a time; CPU, 1 at a time; GPU, 4 concurrent. Each: arc_easy (200 questions, loglikelihood)
and gsm8k (30 questions, greedy generation, up to 96 new tokens). Writes results.json next to this file.
"""
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = [("arc_easy", 200, None), ("gsm8k", 30, "max_gen_toks=96")]


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def serve(model, device, port, tag):
    log = os.path.join(HERE, f"server_{tag}.log")
    lf = open(log, "w")
    env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "..", "src"))
    p = subprocess.Popen([sys.executable, "-m", "vahana.cli", "serve", model, "--port", str(port), "--device", device,
                          "--slots", "4", "--max-len", "2048", "--name", "olmoe"], env=env, stdout=lf,
                         stderr=subprocess.STDOUT, text=True)
    t0 = time.time()
    while "serving" not in open(log, errors="replace").read():
        if p.poll() is not None or time.time() - t0 > 1800:
            raise SystemExit(f"server did not start ({log})")
        time.sleep(2)
    return p, lf


def lm_eval(model, port, task, limit, gen, conc, out):
    args = [sys.executable, "-m", "lm_eval", "run", "--model", "local-completions", "--model_args",
            f"base_url=http://127.0.0.1:{port}/v1/completions,model=olmoe,tokenizer={model},"
            f"num_concurrent={conc},max_retries=1,tokenized_requests=True,timeout=3600",
            "--tasks", task, "--limit", str(limit), "--log_samples", "--output_path", out, "--seed", "1234"]
    if gen:
        args += ["--gen_kwargs", gen]
    t = time.time()
    r = subprocess.run(args, capture_output=True, text=True, encoding="utf-8", errors="replace",
                       env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    if r.returncode != 0:
        print(r.stdout[-2000:], r.stderr[-4000:])
        raise SystemExit(f"lm_eval failed on {task}")
    res = json.load(open(sorted(glob.glob(os.path.join(out, "**", "results_*.json"), recursive=True))[-1]))
    samples = [json.loads(line) for f in glob.glob(os.path.join(out, "**", f"samples_{task}_*.jsonl"),
                                                   recursive=True) for line in open(f, encoding="utf-8")]
    samples.sort(key=lambda s: s["doc_id"])
    recs = [{"doc_id": s["doc_id"], "resps": s["resps"], "filtered_resps": s["filtered_resps"]} for s in samples]
    return {"task": task, "seconds": round(time.time() - t, 1), "metrics": res["results"][task], "records": recs,
            "hash": hashlib.sha256(json.dumps(recs, sort_keys=True).encode()).hexdigest()[:24]}


def main():
    model = sys.argv[1]
    want = sys.argv[2].split(",") if len(sys.argv) > 2 else ["gpu_1", "cpu_1", "gpu_4"]
    outfile = sys.argv[3] if len(sys.argv) > 3 else "results.json"
    runs = {}
    for tag, device, conc in (("gpu_1", "cuda", 1), ("cpu_1", "cpu", 1), ("gpu_4", "cuda", 4)):
        if tag not in want:
            continue
        port = free_port()
        p, lf = serve(model, device, port, tag)
        try:
            runs[tag] = {}
            for task, limit, gen in TASKS:
                out = os.path.join(HERE, "out", tag, task)
                shutil.rmtree(out, ignore_errors=True)
                r = lm_eval(model, port, task, limit, gen, conc, out)
                runs[tag][task] = r
                m = {k: v for k, v in r["metrics"].items() if isinstance(v, float)}
                print(f"{tag} {task}: {m} hash {r['hash']} ({r['seconds']}s)", flush=True)
        finally:
            p.terminate()
            p.wait(120)
            lf.close()
    verdict = {}
    for task, _, _ in TASKS:
        h = {tag: runs[tag][task]["hash"] for tag in runs}
        a = runs[next(iter(runs))][task]["records"]
        diff = {tag: sum(1 for x, y in zip(a, runs[tag][task]["records"]) if x != y) for tag in runs}
        verdict[task] = {"hashes": h, "records_differing_from_first_run": diff, "identical": len(set(h.values())) == 1}
        print(task, verdict[task], flush=True)
    json.dump({"verdict": verdict, "runs": {t: {k: {kk: vv for kk, vv in v.items() if kk != "records"}
                                                for k, v in r.items()} for t, r in runs.items()}},
              open(os.path.join(HERE, outfile), "w"), indent=1)
    with open(os.path.join(HERE, outfile.replace(".json", "_records.json")), "w") as f:   # per-question records
        json.dump({t: {k: v["records"] for k, v in r.items()} for t, r in runs.items()}, f)


if __name__ == "__main__":
    main()
