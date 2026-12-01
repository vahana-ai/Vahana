"""D2 timing runs.

B2  python timing.py ttft MODEL_DIR        time to first token for a 2,048-token repeated prefix + 40 new tokens
                                          (cache hits) vs the same shape with fresh prefixes (misses); one server
B4  python timing.py stall MODEL_DIR      p95 gap between streamed tokens of a long answer while 6 other requests
                                          with new 1,100-token prompts arrive: cache off vs cache on (every one stored)

Prompts are token ids (exact lengths). Writes <mode>.json next to this file.
"""
import http.client
import json
import os
import random
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


class Server:
    def __init__(self, model, extra, tag):
        self.port = free_port()
        self.log = os.path.join(HERE, f"server_{tag}.log")
        self.lf = open(self.log, "w")
        env = dict(os.environ, PYTHONPATH=os.path.join(HERE, "..", "..", "src"))
        self.p = subprocess.Popen([sys.executable, "-m", "vahana.cli", "serve", model, "--port", str(self.port)]
                                  + extra, env=env, stdout=self.lf, stderr=subprocess.STDOUT, text=True)
        t0 = time.time()
        while "serving" not in open(self.log, errors="replace").read():
            if self.p.poll() is not None or time.time() - t0 > 1800:
                raise SystemExit(f"server did not start (see {self.log})")
            time.sleep(2)

    def post(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        t = time.perf_counter()
        c.request("POST", "/v1/completions", json.dumps(body), {"Content-Type": "application/json"})
        r = json.loads(c.getresponse().read())
        if "error" in r:
            raise RuntimeError(r["error"])
        return time.perf_counter() - t, r

    def stream_gaps(self, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=1800)
        c.request("POST", "/v1/completions", json.dumps({**body, "stream": True}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        times = []
        while True:
            line = r.readline()
            if not line:
                break
            if line.startswith(b"data: ") and b"[DONE]" not in line:
                times.append(time.perf_counter())
        return [b - a for a, b in zip(times, times[1:])]

    def close(self):
        self.p.terminate()
        self.p.wait(60)
        self.lf.close()


def ids(rng, n, vocab=30000):
    return [rng.randrange(100, vocab) for _ in range(n)]


def ttft(model):
    rng = random.Random(7)
    d = tempfile.mkdtemp(prefix="vahana_prefix_")
    s = Server(model, ["--slots", "2", "--max-len", "2304", "--prefix-cache", d], "ttft")
    try:
        prefix = ids(rng, 2048)
        s.post({"prompt": prefix + ids(rng, 40), "max_tokens": 1})          # stores the prefix
        time.sleep(5)                                                       # let the store thread write it
        hit, miss = [], []
        if os.environ.get("ORDER") == "blocked":          # an agent session: follow-ups back to back, then misses
            for i in range(5):
                hit.append(s.post({"prompt": prefix + ids(rng, 40), "max_tokens": 1})[0])
                print(f"hit {hit[-1]:.2f}s", flush=True)
            for i in range(5):
                miss.append(s.post({"prompt": ids(rng, 2048) + ids(rng, 40), "max_tokens": 1})[0])
                print(f"miss {miss[-1]:.2f}s", flush=True)
        else:                                             # alternating: each miss pages out what the next hit needs
            for i in range(5):
                dt, _ = s.post({"prompt": ids(rng, 2048) + ids(rng, 40), "max_tokens": 1})
                miss.append(dt)
                time.sleep(3)
                dt, _ = s.post({"prompt": prefix + ids(rng, 40), "max_tokens": 1})
                hit.append(dt)
                print(f"miss {miss[-1]:.2f}s  hit {hit[-1]:.2f}s", flush=True)
        res = {"hit_s": hit, "miss_s": miss, "median_hit": statistics.median(hit),
               "median_miss": statistics.median(miss)}
    finally:
        s.close()
    print(f"median first token: hit {res['median_hit']:.2f}s, miss {res['median_miss']:.2f}s")
    return res


def stall(model):
    res = {}
    for tag, extra in (("off", []), ("on", ["--prefix-cache", tempfile.mkdtemp(prefix="vahana_prefix_")])):
        rng = random.Random(11)
        s = Server(model, ["--slots", "3", "--max-len", "1536"] + extra, f"stall_{tag}")
        try:
            s.post({"prompt": ids(rng, 64), "max_tokens": 8})               # warm up
            gaps = []
            th = threading.Thread(target=lambda: gaps.extend(s.stream_gaps(
                {"prompt": ids(random.Random(3), 64), "max_tokens": 300, "temperature": 0})))
            th.start()
            time.sleep(2)
            for i in range(6):                                             # new long prompts: each stored when on
                s.post({"prompt": ids(rng, 1100), "max_tokens": 2})
            th.join()
            g = sorted(gaps)
            res[tag] = {"gaps_ms": [round(x * 1e3, 2) for x in gaps], "p50_ms": 1e3 * g[len(g) // 2],
                        "p95_ms": 1e3 * g[int(len(g) * 0.95)]}
            print(f"cache {tag}: p50 {res[tag]['p50_ms']:.1f} ms  p95 {res[tag]['p95_ms']:.1f} ms", flush=True)
        finally:
            s.close()
    res["p95_ratio"] = res["on"]["p95_ms"] / res["off"]["p95_ms"]
    print(f"p95 on/off: {res['p95_ratio']:.2f}")
    return res


if __name__ == "__main__":
    mode, model = sys.argv[1], sys.argv[2]
    out = ttft(model) if mode == "ttft" else stall(model)
    out["model"] = os.path.basename(model.rstrip("/\\"))
    tag = mode + ("_blocked" if mode == "ttft" and os.environ.get("ORDER") == "blocked" else "")
    json.dump(out, open(os.path.join(HERE, f"{tag}.json"), "w"), indent=1)
