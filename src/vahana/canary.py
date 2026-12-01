"""vahana canary (D7): a hardware check that works across vendors.

Vahana's arithmetic gives one golden answer on every supported CPU and GPU, so a device that computes any other bits
is faulty (silent data corruption), misconfigured (a wrong driver or library), or not running what it claims. Canary
runs a small battery on every device and reports PASS/FAIL:

- models:    tiny MoE models of the selftest families (numpy-seeded weights, identical everywhere) covering dense
             attention, MLA, linear attention and sink attention; each must reproduce its reference hash for the
             installed transformers version.
- sampler:   the exact sampler over fixed logits must reproduce a fixed token stream (pure fp64 IEEE arithmetic on
             the host CPU, so it runs once per pass, not per device).
- receipts:  optional real receipts (--receipt FILE --model DIR) must verify on each device.
- agreement: with more than one device, all devices must give the same hashes (needs no reference at all).

  vahana canary [--device cpu|cuda|all] [--families a,b] [--receipt r.json --model DIR] [--json report.json]
                [--every MINUTES] [--inject expert|attention|logits]

--inject flips one bit (--bit, default the lowest mantissa bit) of one value (one expert's output, one attention
output, or the final logits) once per model run, to demonstrate detection. Injected faults are not real hardware
faults. A flip that rounds away before it reaches the output ("masked") changes nothing a user receives, and no
output-based check can see it; Canary catches every flip that changes the model's output, since the hash covers
every step's fp32 logits and every token.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import socket
import sys
import time

# Families chosen to exercise every attention kind and expert layout Vahana supports.
DEFAULT_FAMILIES = ["mixtral", "olmoe", "qwen3_moe", "deepseek_v3", "qwen3_5_moe_text", "gpt_oss"]
SAMPLER_REF = "15b4e850ddd9f5f815e5c90e"     # 256 exact-sampler draws over fixed logits (see sampler_check)
SITES = ("expert", "attention", "logits")


# ------------------------------------------------------------------------------------------------- fault injection
def _flip_bit(t, index: int = 0, bit: int = 0) -> None:
    """In place: flip one bit of one element (bf16/fp16 via int16, fp32 via int32). bit 0 is the lowest mantissa bit;
    for bf16, bits 0-6 are mantissa, 7-14 exponent, 15 sign."""
    import torch
    if not t.is_contiguous():                 # reshape would copy and the flip would be lost
        raise ValueError("cannot inject into a non-contiguous tensor")
    flat = t.view(-1)
    k = index % flat.numel()
    width = 16 if flat.dtype in (torch.bfloat16, torch.float16) else 32 if flat.dtype == torch.float32 else None
    if width is not None and not 0 <= bit < width:
        raise ValueError(f"bit {bit} is outside {flat.dtype} (0-{width - 1})")
    if flat.dtype in (torch.bfloat16, torch.float16):
        v = flat[k:k + 1].view(torch.int16)
        v.bitwise_xor_(torch.tensor(1 << bit, dtype=torch.int32).to(torch.int16))
    elif flat.dtype == torch.float32:
        v = flat[k:k + 1].view(torch.int32)
        v.bitwise_xor_(torch.tensor(1 << bit, dtype=torch.int64).to(torch.int32))
    else:
        raise TypeError(f"cannot inject into {flat.dtype}")


def _site_module(model, site: str):
    """The module whose output gets the flip: layer 0's experts / attention, or the LM head."""
    mods = dict(model.named_modules())
    if site == "logits":
        return mods["lm_head"]
    for name, m in mods.items():
        if site == "expert" and name.endswith(".mlp.experts"):
            return m
        if site == "attention" and (name.endswith(".self_attn") or name.endswith(".linear_attn")):
            return m
    raise KeyError(f"no {site} module found")


def inject(model, site: str, call: int = 1, bit: int = 0):
    """Flip one bit in the site's output on its `call`-th forward (0-based), once. Returns the hook handle."""
    state = {"n": 0, "done": False}

    def hook(_m, _a, out):
        if not state["done"] and state["n"] == call:
            t = out[0] if isinstance(out, (tuple, list)) else out
            t = getattr(t, "logits", t)
            _flip_bit(t, index=t.shape[-1] // 2 if t.dim() else 0, bit=bit)
            state["done"] = True
        state["n"] += 1
        return out
    h = _site_module(model, site).register_forward_hook(hook)
    h.state = state
    return h


# ------------------------------------------------------------------------------------------------------- checks
def model_check(fam: str, device, inject_site: str | None = None, bit: int = 0) -> str:
    """Hash of a tiny family model's greedy decode on `device` (selftest's exact procedure)."""
    import torch
    from . import decode, loader, selftest
    cfg, m = selftest.build(fam)
    m = m.to(device)
    model, _ = loader.prepare(m)
    h = inject(model, inject_site, bit=bit) if inject_site else None
    ids, am = selftest.prompts(cfg.vocab_size)
    try:
        r = decode.generate(model, ids.to(device), am.to(device), max_new_tokens=selftest.STEPS,
                            graph=device.type == "cuda" and h is None, return_logits=True)
    finally:
        if h is not None:
            h.remove()
    if h is not None and not h.state["done"]:
        raise RuntimeError(f"injection at {inject_site} did not fire")
    s = hashlib.sha256()
    s.update(r["logits"].float().cpu().contiguous().numpy().tobytes())
    s.update(r["ids"].cpu().to(torch.int64).contiguous().numpy().tobytes())
    return s.hexdigest()[:24]


def sampler_check() -> str:
    """256 exact-sampler draws (T=0.8, top-p 0.9, seed 1234) over fixed logits: pure fp64 IEEE operations."""
    import numpy as np
    from . import receipt as r
    rs = np.random.RandomState(5)
    lg = (rs.standard_normal((4, 512)) * 3).astype(np.float32)
    toks = [r.sample_row(lg[i % 4], 0.8, 0.9, r._uniform(1234, i, 0)) for i in range(256)]
    return hashlib.sha256(np.array(toks, dtype="<i8").tobytes()).hexdigest()[:24]


def receipt_check(path: str, model_dir: str, device: str, models: dict | None = None) -> dict:
    """Verify one receipt on one device. `models` caches loaded models across passes (--every)."""
    from . import loader
    from . import receipt as r
    rec = r.load(path)
    key = (model_dir, str(device))
    model = models.get(key) if models is not None else None
    if model is None:
        model, _ = loader.load(model_dir, device=device, log=lambda *_: None)
        if models is not None:
            models[key] = model
    v = r.verify(model, rec, model_dir)
    return {"ok": bool(v["ok"]), "first_bad_step": v["first_bad_step"], "steps": v["steps"], "mode": v["mode"]}


# ---------------------------------------------------------------------------------------------------------- run
def devices(arg: str | None) -> list:
    import torch
    if arg in (None, "all"):
        return ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    return [d.strip() for d in arg.split(",")]


def run(devs, families=None, receipts=(), model_dir=None, inject_site=None, log=print, bit: int = 0,
        models: dict | None = None) -> dict:
    """One canary pass. Returns the report dict; report['ok'] is the verdict."""
    import torch
    import transformers
    from . import hybrid, selftest
    families = families or DEFAULT_FAMILIES
    import os
    gold, note = selftest.expected_hashes(json.load(open(selftest.GOLDEN)), transformers.__version__)
    rep = {"canary": "vahana-canary/1", "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "host": {"name": socket.gethostname(), "platform": sys.platform, "machine": platform.machine(),
                    "torch": torch.__version__, "transformers": transformers.__version__},
           "inject": {"site": inject_site, "bit": bit} if inject_site else None, "note": note, "devices": {}}
    from . import __version__
    rep["host"]["vahana"] = __version__
    s = sampler_check()                                 # pure fp64 on the host CPU: once per pass, not per device
    rep["sampler"] = {"ok": s == SAMPLER_REF, "hash": s, "want": SAMPLER_REF}
    log(f"  host  sampler                  {'PASS' if s == SAMPLER_REF else 'FAIL'}  {s}")
    for d in devs:
        dev = torch.device(d)
        info = {"isa": hybrid.ext().isa()} if dev.type == "cpu" else {"gpu": torch.cuda.get_device_name()}
        checks, t0 = {}, time.time()
        for fam in families:
            t = time.time()
            try:
                got = model_check(fam, dev, inject_site, bit)
            except Exception as e:  # noqa: BLE001
                got = f"error: {type(e).__name__}: {str(e)[:160]}"
            ok = gold.get(fam) == got
            checks[f"model:{fam}"] = {"ok": ok, "hash": got, "want": gold.get(fam), "s": round(time.time() - t, 2)}
            log(f"  {d:5s} model:{fam:18s} {'PASS' if ok else 'FAIL'}  {got}")
        for p in receipts:
            try:
                v = receipt_check(p, model_dir, d, models)
            except Exception as e:  # noqa: BLE001
                v = {"ok": False, "error": f"{type(e).__name__}: {str(e)[:160]}"}
            checks[f"receipt:{os.path.basename(p)}"] = v
            log(f"  {d:5s} receipt:{os.path.basename(p):16s} {'PASS' if v['ok'] else 'FAIL'}")
        rep["devices"][d] = {**info, "ok": all(c["ok"] for c in checks.values()), "checks": checks,
                             "seconds": round(time.time() - t0, 1)}
    if len(devs) > 1:                                   # every device must agree with every other: no reference needed
        keys = [k for k in rep["devices"][devs[0]]["checks"] if k.startswith("model:")]
        dis = [k for k in keys if len({rep["devices"][d]["checks"][k]["hash"] for d in devs}) != 1]
        rep["agreement"] = {"ok": not dis, "differ": dis}
    rep["ok"] = (all(v["ok"] for v in rep["devices"].values()) and rep["sampler"]["ok"]
                 and rep.get("agreement", {"ok": True})["ok"])
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("vahana canary")
    ap.add_argument("--device", default=None, help="cpu, cuda, a comma list, or all (default: every device here)")
    ap.add_argument("--families", default=None, help=f"default: {','.join(DEFAULT_FAMILIES)}")
    ap.add_argument("--receipt", action="append", default=[], help="also verify this receipt on each device")
    ap.add_argument("--model", default=None, help="model directory for --receipt")
    ap.add_argument("--json", default=None, help="write the report here")
    ap.add_argument("--every", type=float, default=None, help="repeat every N minutes (a fleet daemon)")
    ap.add_argument("--inject", choices=SITES, default=None, help="flip one bit to demonstrate detection")
    ap.add_argument("--bit", type=int, default=0, help="which bit --inject flips (bf16: 0-6 mantissa, 7-14 "
                                                       "exponent, 15 sign; default 0, the lowest)")
    a = ap.parse_args(argv)
    if a.receipt and not a.model:
        ap.error("--receipt needs --model")
    if not 0 <= a.bit <= 31:
        ap.error("--bit must be 0-31 (bf16 values: 0-15)")
    if a.families:
        from . import selftest
        bad = [f for f in a.families.split(",") if f not in selftest.FAMILIES]
        if bad:
            ap.error(f"unknown families {bad}")
    devs = devices(a.device)
    fams = a.families.split(",") if a.families else None
    models: dict = {}                                   # receipt models stay loaded between --every passes
    while True:
        t = time.time()
        print(f"vahana canary: devices {devs}" + (f", INJECTING one bit flip at {a.inject}" if a.inject else ""),
              flush=True)
        rep = run(devs, fams, a.receipt, a.model, a.inject, log=lambda m: print(m, flush=True), bit=a.bit,
                  models=models)
        if rep.get("note"):
            print("  note:", rep["note"])
        if "agreement" in rep:
            print(f"  agreement across devices: {'PASS' if rep['agreement']['ok'] else 'FAIL ' + str(rep['agreement']['differ'])}")
        print(f"vahana canary: {'PASS' if rep['ok'] else 'FAIL'}  ({time.time() - t:.1f}s)", flush=True)
        if a.json:
            with open(a.json, "w") as f:
                json.dump(rep, f, indent=1)
        if not a.every:
            return 0 if rep["ok"] else 1
        time.sleep(max(0.0, a.every * 60 - (time.time() - t)))


if __name__ == "__main__":
    sys.exit(main())
