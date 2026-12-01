"""D8 B5: what asking for logprobs (top 5) costs, end to end, on a served model.

Starts `vahana serve MODEL` on a free port, warms up, then alternates N requests without and with logprobs (greedy,
same prompt, max_tokens 128) and reports completion tokens / wall time for each (the logprob computation after
generation is included). Writes overhead.json next to this file.

    python experiments/d8_logprobs/overhead.py MODEL_DIR [N]
"""
import http.client
import json
import os
import socket
import statistics
import subprocess
import sys
import time

PROMPT = "Write a short history of the printing press, its inventors, and how it changed Europe."


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(port, body):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    t = time.perf_counter()
    c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
    r = json.loads(c.getresponse().read())
    return time.perf_counter() - t, r


def main():
    model, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
    port = free_port()
    env = dict(os.environ, PYTHONPATH=os.path.join(os.path.dirname(__file__), "..", "..", "src"))
    log = os.path.join(os.path.dirname(__file__), "overhead_server.log")
    lf = open(log, "w")
    proc = subprocess.Popen([sys.executable, "-m", "vahana.cli", "serve", model, "--port", str(port)], env=env,
                            stdout=lf, stderr=subprocess.STDOUT, text=True)
    try:
        t0 = time.time()
        while "serving" not in open(log, errors="replace").read():
            if proc.poll() is not None or time.time() - t0 > 900:
                raise SystemExit("server did not start (see overhead_server.log)")
            time.sleep(2)
        base = {"prompt": PROMPT, "max_tokens": 128, "temperature": 0, "ignore_eos": True}
        for _ in range(2):
            post(port, base)
            post(port, {**base, "logprobs": 5})
        off, on = [], []
        for i in range(n):
            for want, acc in ((False, off), (True, on)) if i % 2 == 0 else ((True, on), (False, off)):
                dt, r = post(port, {**base, "logprobs": 5} if want else base)
                k = r["usage"]["completion_tokens"]
                acc.append(k / dt)
                print(f"{'logprobs' if want else 'plain   '} {k} tokens {dt:.2f}s {k / dt:.2f} tok/s", flush=True)
        mo, mn = statistics.median(off), statistics.median(on)
        res = {"model": os.path.basename(model.rstrip("/\\")), "n": n, "plain_tok_s": off, "logprobs_tok_s": on,
               "median_plain": mo, "median_logprobs": mn, "cost_pct": 100 * (mo - mn) / mo}
        json.dump(res, open(os.path.join(os.path.dirname(__file__), "overhead.json"), "w"), indent=1)
        print(f"median plain {mo:.2f} tok/s, with logprobs {mn:.2f} tok/s: cost {res['cost_pct']:.1f}%")
    finally:
        proc.terminate()
        lf.close()


if __name__ == "__main__":
    main()
