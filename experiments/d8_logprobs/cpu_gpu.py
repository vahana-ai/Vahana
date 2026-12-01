"""D8 B2: the same requests give bit-identical logprobs and top-k lists on the CPU and the GPU.

For each canary family: greedy and sampled generation on each device, logprobs (top 5) of every generated token,
and teacher-forced scoring of the same tokens. Writes cpu_gpu.json next to this file.

    python experiments/d8_logprobs/cpu_gpu.py        (needs a CUDA torch)
"""
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from vahana import canary, decode, loader, logprobs, receipt, selftest  # noqa: E402

PROMPT = [5, 17, 42, 99, 3, 250, 7, 64, 11, 300]


def run(fam, dev):
    _, m = selftest.build(fam)
    m = m.to(dev)
    mm = loader.prepare(m)[0]
    res = {}
    for name, smp in (("greedy", None), ("sampled", (0.8, 0.9, 21))):
        s = receipt.ExactSampler(*smp) if smp else None
        r = decode.generate(mm, torch.tensor([PROMPT], device=dev), max_new_tokens=8, return_logits=True, sampler=s,
                            graph=dev.type == "cuda")
        toks = r["ids"].view(-1).tolist()
        rows = logprobs.rows(r["logits"], toks, 5)
        sc = logprobs.score(mm, PROMPT, toks, 5)
        res[name] = {"tokens": toks, "logprobs": [x[0] for x in rows], "top": [x[1] for x in rows],
                     "score_equals_generation": sc == rows,
                     "hash": hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:24]}
    return res


def main():
    out = {"families": {}, "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}
    ok = True
    for fam in canary.DEFAULT_FAMILIES:
        c, g = run(fam, torch.device("cpu")), run(fam, torch.device("cuda"))
        same = all(c[k]["hash"] == g[k]["hash"] and c[k]["tokens"] == g[k]["tokens"] for k in c)
        sc = all(c[k]["score_equals_generation"] and g[k]["score_equals_generation"] for k in c)
        ok &= same and sc
        out["families"][fam] = {"cpu_equals_gpu": same, "score_equals_generation": sc,
                                "hashes": {k: c[k]["hash"] for k in c},
                                "example": {"tokens": c["sampled"]["tokens"][:3],
                                            "logprobs": c["sampled"]["logprobs"][:3]}}
        print(f"{fam:18s} cpu==gpu {same}  score==generation {sc}  {c['sampled']['hash']}", flush=True)
    out["ok"] = ok
    json.dump(out, open(os.path.join(os.path.dirname(__file__), "cpu_gpu.json"), "w"), indent=1)
    print("B2", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
