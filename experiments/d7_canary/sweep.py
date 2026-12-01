"""D7 detection sweep: inject one bit flip per run at each site, family and bit position; record whether Canary's
hash changed (detected) or not (the flip was masked: it rounded away and the model's output is bit-identical).

  python experiments/d7_canary/sweep.py --device cpu --out sweep_cpu.json
"""
import argparse
import json
import time

import torch

from vahana import canary, selftest
import transformers

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cpu")
ap.add_argument("--bits", default="0,2,4,6,7,10,14,15")
ap.add_argument("--out", default="sweep.json")
a = ap.parse_args()
dev = torch.device(a.device)
bits = [int(b) for b in a.bits.split(",")]
gold, _ = selftest.expected_hashes(json.load(open(selftest.GOLDEN)), transformers.__version__)
rows, t0 = [], time.time()
for site in canary.SITES:
    for fam in canary.DEFAULT_FAMILIES:
        clean = canary.model_check(fam, dev)
        assert clean == gold[fam], (fam, clean)
        for b in bits:
            h = canary.model_check(fam, dev, site, b)
            rows.append({"site": site, "family": fam, "bit": b, "detected": h != clean})
            print(site, fam, b, "DETECTED" if h != clean else "masked", flush=True)
summary = {}
for site in canary.SITES:
    for b in bits:
        r = [x for x in rows if x["site"] == site and x["bit"] == b]
        summary[f"{site}/bit{b}"] = f"{sum(x['detected'] for x in r)}/{len(r)}"
json.dump({"device": str(dev), "torch": torch.__version__, "transformers": transformers.__version__,
           "seconds": round(time.time() - t0, 1), "summary": summary, "rows": rows}, open(a.out, "w"), indent=1)
print(json.dumps(summary, indent=1))
