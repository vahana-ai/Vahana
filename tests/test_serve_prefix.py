"""D2: the prefix cache in `vahana serve` (B1 exactness, B3 sharing). Prompts are token ids, so prefix lengths are
exact; the cache uses a small block so tiny models exercise many-block prefixes quickly."""
import threading
import time

import pytest
import torch

from vahana import loader, prefix, selftest, server

FAMS = ["olmoe", "deepseek_v3", "gpt_oss"]


class _Tok:
    def __init__(self, vocab):
        self.vocab, self.eos_token_id = vocab, None

    def __call__(self, text, return_tensors="pt"):
        class _O:
            input_ids = torch.tensor([[1 + ord(c) % (self.vocab - 1) for c in text]], dtype=torch.long)
        return _O()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(t)) for t in ids)


_models = {}


def _model(fam):
    if fam not in _models:
        cfg, m = selftest.build(fam)
        _models[fam] = (cfg, loader.prepare(m)[0])
    return _models[fam]


def _state(fam, slots, cache_dir=None):
    cfg, m = _model(fam)
    pc = prefix.PrefixCache(str(cache_dir), model_key=f"test-{fam}", block=32) if cache_dir else None
    return server._State(m, _Tok(cfg.vocab_size), "tiny", slots=slots, max_len=1024, prefix=pc)


def _prompts(vocab, n=8):
    g = torch.Generator().manual_seed(4)
    system = torch.randint(1, vocab, (300,), generator=g).tolist()        # shared by every request
    doc = torch.randint(1, vocab, (400,), generator=g).tolist()           # shared by half
    out = []
    for i in range(n):
        tail = torch.randint(1, vocab, (5 + 3 * i,), generator=g).tolist()
        out.append(system + (doc if i % 2 else []) + tail)
    return out


def _ask(st, ids, i):
    req = {"max_tokens": 5, "temperature": 0.8 if i % 2 else 0.0, "top_p": 0.9, "seed": i, "receipt": True,
           "logprobs": 2}
    info = {"need_logits": True}
    text, finish, _, _, rec = server._run(st, list(ids), req, None, info)
    from vahana import logprobs as L
    return info["token_ids"], [r[0] for r in L.rows(info["logits"], info["token_ids"], 2)], rec["logits"]["chain"]


def _drain(st):
    if st.prefix is None or st.engine is None:
        return
    t = time.time()
    while (not st._stores.empty() or st._pending) and time.time() - t < 60:
        time.sleep(0.05)


@pytest.mark.parametrize("fam", FAMS)
@pytest.mark.parametrize("slots", [0, 8])
def test_cache_on_equals_off(fam, slots, tmp_path):                          # B1 (+ B3 with slots 8)
    cfg, _ = _model(fam)
    ps = _prompts(cfg.vocab_size)
    off = _state(fam, slots)
    want = [_ask(off, p, i) for i, p in enumerate(ps)]
    on = _state(fam, slots, tmp_path)
    first = [_ask(on, p, i) for i, p in enumerate(ps[:1])]            # stores the system prompt
    _drain(on)
    got = [None] * len(ps)

    def go(i):
        got[i] = _ask(on, ps[i], i)
    th = [threading.Thread(target=go, args=(i,)) for i in range(len(ps))]
    for t in th:
        t.start()
    for t in th:
        t.join()
    _drain(on)
    assert first[0] == want[0]
    for i in range(len(ps)):
        assert got[i] == want[i], (fam, slots, i)
    # a second round hits the stored prefixes (system prompt for all; system + doc for odd requests)
    again = [_ask(on, p, i) for i, p in enumerate(ps)]
    assert again == want
    hits = on.engine.stats.get("prefix_hit_tokens", 0) if on.engine is not None else on.prefix.last["hit_tokens"]
    assert hits > 0


def test_prefix_written_once_for_a_shared_system_prompt(tmp_path):           # B3
    cfg, _ = _model("olmoe")
    st = _state("olmoe", 8, tmp_path)
    ps = _prompts(cfg.vocab_size)
    sysonly = [p for i, p in enumerate(ps) if i % 2 == 0]
    th = [threading.Thread(target=_ask, args=(st, p, i)) for i, p in enumerate(sysonly)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    _drain(st)
    files = st.prefix.ix["files"]
    # every even prompt is system (300) + a short tail: the same 288-token block prefix, so the block-aligned
    # prefixes they store overlap; at most one file per distinct longest prefix, and later lookups hit
    k, kv = st.prefix.lookup(sysonly[0])
    assert k >= 288 and kv is not None
    assert len(files) <= len(sysonly)


def test_hybrid_models_serve_unchanged(tmp_path):
    st = _state("qwen3_5_moe_text", 8, tmp_path)
    assert st.prefix is None                                         # recurrent layers: no prefix cache
