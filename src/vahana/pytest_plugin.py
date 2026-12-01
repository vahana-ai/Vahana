"""Snapshot tests for LLM output that never flake (pytest plugin, registered by installing Vahana).

    def test_summary(vahana_snapshot):
        out = vahana_snapshot("Summarize: ...", model="models/OLMoE-1B-7B-0924", max_tokens=32)
        assert "press" in out.text

The first run records the answer as a Vahana receipt in `__vahana_snapshots__/` next to the test file; every later
run checks it bit for bit with one teacher-forced pass (no generation), on any CPU or GPU Vahana runs on, and fails
at the first differing step when the weights, prompt, settings or model code changed. `pytest --vahana-update`
re-records. On CI (the CI environment variable set) a missing snapshot fails instead of being recorded.

`model` is a model directory, an already loaded `(model, tokenizer)` pair, or "selftest:<family>" (Vahana's tiny
built-in models, with a byte tokenizer). `--vahana-device cpu|cuda` (default cpu) picks where models load.
"""
from __future__ import annotations

import json
import os
import re

import pytest

_MODELS: dict = {}


def pytest_addoption(parser):
    g = parser.getgroup("vahana")
    g.addoption("--vahana-update", action="store_true", help="re-record every Vahana snapshot used by the run")
    g.addoption("--vahana-device", default="cpu", help="device Vahana snapshot models load on (cpu or cuda)")


class _ByteTok:
    """A tokenizer for models without one: UTF-8 bytes folded into the vocabulary."""

    def __init__(self, vocab):
        self.vocab, self.eos_token_id = vocab, None

    def encode(self, text):
        return [1 + b % (self.vocab - 1) for b in text.encode("utf-8")]

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(t)) for t in ids)


def _load(model, device):
    """(model, tokenizer, model_dir or None) for a directory, a (model, tokenizer) pair or 'selftest:<family>'."""
    if isinstance(model, tuple):
        return model[0], model[1], None
    key = (model, device)
    if key not in _MODELS:
        from . import loader
        if model.startswith("selftest:"):
            from . import selftest
            cfg, m = selftest.build(model.split(":", 1)[1])
            mm = loader.prepare(m.to(device))[0]
            _MODELS[key] = (mm, _ByteTok(cfg.vocab_size), None)
        else:
            mm, _ = loader.load(model, device=device, log=lambda *a: None)
            tok = None
            try:
                from transformers import AutoTokenizer
                tok = AutoTokenizer.from_pretrained(model)
                if not _encode(tok, "probe text"):               # no tokenizer files: something that encodes nothing
                    tok = None
            except Exception:  # noqa: BLE001 - a checkpoint without tokenizer files
                tok = None
            if tok is None:
                tok = _ByteTok(mm.config.get_text_config().vocab_size)
            _MODELS[key] = (mm, tok, model)
    return _MODELS[key]


def _encode(tok, text):
    if hasattr(tok, "encode") and isinstance(tok, _ByteTok):
        return tok.encode(text)
    return tok(text, return_tensors="pt").input_ids[0].tolist()


class SnapshotResult:
    def __init__(self, text, ids, receipt, status, path):
        self.text, self.ids, self.receipt, self.status, self.path = text, ids, receipt, status, path

    def __repr__(self):
        return f"SnapshotResult({self.status}, {len(self.ids)} tokens, {self.path})"


class SnapshotMismatch(AssertionError):
    pass


def _path(request, name, n):
    d = os.path.join(os.path.dirname(str(request.node.fspath)), "__vahana_snapshots__")
    test = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.name)
    mod = os.path.splitext(os.path.basename(str(request.node.fspath)))[0]
    return os.path.join(d, f"{mod}__{test}__{name or n}.json")


def _token_at(rec, lg, step):
    """The token these weights choose at `step` under the receipt's settings (for the failure message)."""
    from .receipt import _uniform, sample_row
    d = rec["decoding"]
    row = lg[step]
    if d["sampler"] == "greedy":
        return int(row.argmax())
    return sample_row(row.float().cpu().numpy(), d["temperature"], d["top_p"], _uniform(d["seed"], step, 0))


def _check(model, tok, mdir, rec, prompt_ids, settings, path):
    from . import receipt
    if rec.get("prompt_ids") != prompt_ids:
        raise SnapshotMismatch(f"{path}: the prompt changed since the snapshot was recorded "
                               f"({len(rec.get('prompt_ids', []))} -> {len(prompt_ids)} tokens); "
                               f"run pytest --vahana-update if that is intended")
    d = rec["decoding"]
    was = {k: d.get(k) for k in settings}
    if was != settings:
        raise SnapshotMismatch(f"{path}: settings changed since the snapshot was recorded: {was} -> {settings}; "
                               f"run pytest --vahana-update if that is intended")
    v = receipt.verify(model, rec, mdir)
    if v["ok"]:
        return
    bad = [k for k, ok in v["checks"].items() if not ok]
    msg = f"{path}: the model's answer changed (failed checks: {', '.join(bad)})"
    s = v["first_bad_step"]
    if s is not None and s < len(rec["output_ids"]):
        lg, _, _ = receipt.recompute(model, rec, "prefill" if v["mode"] == "prefill" else v["mode"])
        now = _token_at(rec, lg, s) if s < lg.shape[0] else None
        was_t = rec["output_ids"][s]
        msg += (f"\n  first differing step: {s}\n  recorded token: {was_t} {tok.decode([was_t])!r}"
                + (f"\n  token now:      {now} {tok.decode([now])!r}" if now is not None else ""))
    if "weights" in bad:
        msg += "\n  the weights' fingerprint differs from the recorded one"
    raise SnapshotMismatch(msg + "\n  run pytest --vahana-update if the change is intended")


@pytest.fixture
def vahana_snapshot(request):
    """snap(prompt, model=..., max_tokens=32, temperature=0.0, top_p=1.0, seed=0, name=None) -> SnapshotResult."""
    counter = {"n": 0}
    update = request.config.getoption("--vahana-update")
    device = request.config.getoption("--vahana-device")

    def snap(prompt, model, max_tokens: int = 32, temperature: float = 0.0, top_p: float = 1.0, seed: int = 0,
             name: str | None = None):
        import torch

        from . import decode, receipt
        counter["n"] += 1
        m, tok, mdir = _load(model, device)
        path = _path(request, name, counter["n"])
        ids = _encode(tok, prompt) if isinstance(prompt, str) else [int(t) for t in prompt]
        if not ids:
            raise ValueError("vahana_snapshot: the prompt encodes to no tokens")
        smp = receipt.make_sampler(temperature, top_p, seed)
        settings = {"max_new_tokens": int(max_tokens), **(smp.params() if smp else {"sampler": "greedy"})}
        if os.path.exists(path) and not update:
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)["receipt"]
            _check(m, tok, mdir, rec, ids, settings, path)
            out = rec["output_ids"]
            return SnapshotResult(tok.decode(out), out, rec, "verified", path)
        if os.environ.get("CI") and not update:
            raise SnapshotMismatch(f"{path}: no snapshot recorded; run pytest --vahana-update locally and commit "
                                   f"__vahana_snapshots__ (missing snapshots are not recorded on CI)")
        dev = getattr(m, "_vahana_device", None) or next(m.parameters()).device
        p = torch.tensor([ids], dtype=torch.long, device=dev)
        r = decode.generate(m, p, max_new_tokens=int(max_tokens), sampler=smp, return_logits=True,
                            eos_token_id=getattr(tok, "eos_token_id", None), graph=dev.type == "cuda")
        s = None if smp is None else receipt.ExactSampler(temperature, top_p, seed)
        out = [int(t) for t in r["ids"].view(-1).tolist()]
        eos = getattr(tok, "eos_token_id", None)
        rec = receipt.make(m, mdir, p, r, int(max_tokens), eos, s, stop=receipt.stop_reason(out, int(max_tokens), eos))
        rec["produced_on"] = {k: rec["produced_on"][k] for k in ("vahana", "transformers", "torch", "device",
                                                                 "platform", "machine") if k in rec["produced_on"]}
        rec["receipt_id"] = receipt._body_id(rec)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"prompt": prompt if isinstance(prompt, str) else None, "text": tok.decode(out),
                       "receipt": rec}, f, indent=1)
        return SnapshotResult(tok.decode(out), out, rec, "recorded", path)

    return snap
