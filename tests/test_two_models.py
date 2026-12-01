"""Two Vahana models in one process must not share expert state.

The CPU kernel keeps one table of expert weights per layer slot; before the fix, preparing a second model overwrote
the first model's slots and the first model silently computed with the second model's experts (found while writing
the D4 receipt vectors; it also made `vahana canary --every --receipt` fail healthy machines from its second pass)."""
import hashlib

import torch

from vahana import decode, engine, loader, selftest

IDS = torch.tensor([[5, 17, 42, 99, 3, 250, 7, 64]])


def _hash(m):
    r = decode.generate(m, IDS, max_new_tokens=4, return_logits=True, graph=False)
    return hashlib.sha256(r["logits"].float().numpy().tobytes() + r["ids"].numpy().tobytes()).hexdigest()


def _prep(fam):
    _, m = selftest.build(fam)
    return loader.prepare(m)[0]


def test_interleaved_models_keep_their_own_bits():
    a = _prep("olmoe")
    ha = _hash(a)
    b = _prep("qwen3_moe")                       # takes the same slots
    hb = _hash(b)
    assert _hash(a) == ha                        # a re-registers its experts
    assert _hash(b) == hb
    c = _prep("deepseek_v3")
    _hash(c)
    assert _hash(a) == ha and _hash(b) == hb
    assert _hash(_prep("qwen3_moe")) == hb       # a fresh copy agrees


def test_engine_reclaims_its_slots():
    a = _prep("olmoe")
    want = decode.generate(a, IDS, max_new_tokens=5, graph=False)["ids"].view(-1).tolist()
    eng = engine.make(a, slots=2, max_len=64, graph=False)
    _prep("qwen3_moe")                            # another model takes the slots before the engine runs
    r = eng.submit(IDS[0].tolist(), 5)
    while not r.done.is_set():
        eng.step()
    assert r.ids == want
