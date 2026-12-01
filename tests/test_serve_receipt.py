"""D1: receipts from the OpenAI-compatible server (vahana serve), on tiny selftest models.

B1 greedy and sampled requests return receipts that verify; B2 inside a continuous batch each receipt verifies and
equals the same request's solo receipt; B3 a stop-string stop verifies (stop: client); B4 an edited receipt fails;
B5 requests without "receipt" record no logits."""
import copy
import threading

import pytest
import torch

from vahana import loader, receipt, selftest, server


class _Tok:
    """Stand-in tokenizer: text -> fixed ids, ids -> space-separated numbers (enough for the server's text logic)."""

    def __init__(self, vocab, eos):
        self.vocab, self.eos_token_id = vocab, eos

    def __call__(self, text, return_tensors="pt"):
        ids = [(7 * ord(c) + 3 * i) % (self.vocab - 1) + 1 for i, c in enumerate(text)]

        class _O:
            input_ids = torch.tensor([ids], dtype=torch.long)
        return _O()

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(int(t)) for t in ids)


def _state(fam, slots):
    cfg, m = selftest.build(fam)
    model, _ = loader.prepare(m)
    tok = _Tok(cfg.vocab_size, eos=None)
    return server._State(model, tok, "tiny", slots=slots, max_len=512, fp={"sha256": "0" * 64, "mode": "headers"})


PROMPTS = ["the quick brown fox", "exact inference on any machine", "a", "mixture of experts models, "
           "bigger than the gpu", "hello world", "receipts", "bit for bit", "zz"]


def _ask(st, i, temp=0.0, receipt_on=True, max_tokens=None, stop=None):
    req = {"max_tokens": max_tokens or (4 + i % 4), "temperature": temp, "top_p": 0.9, "seed": 11 + i,
           "receipt": receipt_on}
    if stop is not None:
        req["stop"] = stop
    return server._run(st, PROMPTS[i % len(PROMPTS)], req)


@pytest.mark.parametrize("fam", ["olmoe", "qwen3_moe", "qwen3_5_moe_text"])
@pytest.mark.parametrize("slots", [0, 8])
def test_served_receipts_verify(fam, slots):                               # B1
    st = _state(fam, slots)
    for i, temp in enumerate([0.0, 0.7]):
        text, finish, n_in, n_out, rec = _ask(st, i, temp)
        assert rec is not None and rec["format"] == receipt.FORMAT
        v = receipt.verify(st.model, rec)
        assert v["ok"], v
        assert rec["decoding"]["stop"] in ("eos", "length")


@pytest.mark.parametrize("fam", ["olmoe", "qwen3_5_moe_text"])
def test_batched_receipts_equal_solo(fam):                                 # B2
    solo = _state(fam, 0)
    want = [_ask(solo, i, 0.7 if i % 2 else 0.0)[4] for i in range(8)]
    st = _state(fam, 8)
    got = [None] * 8

    def go(i):
        got[i] = _ask(st, i, 0.7 if i % 2 else 0.0)[4]
    th = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for i in range(8):
        assert got[i]["output_ids"] == want[i]["output_ids"], i
        assert got[i]["logits"]["chain"] == want[i]["logits"]["chain"], i
        assert receipt.verify(st.model, got[i])["ok"], i


@pytest.mark.parametrize("slots", [0, 8])
def test_stop_string_receipt_verifies(slots):                              # B3
    st = _state("olmoe", slots)
    full = _ask(st, 3, max_tokens=8)
    toks = full[4]["output_ids"]
    assert len(toks) >= 3
    stop = str(toks[1])                       # the text is space-separated ids: stop when token 2 appears
    text, finish, _, n_out, rec = _ask(st, 3, max_tokens=8, stop=stop)
    assert finish == "stop" and rec["decoding"]["stop"] == "client"
    assert len(rec["output_ids"]) < 8
    assert rec["output_ids"] == toks[:len(rec["output_ids"])]
    v = receipt.verify(st.model, rec)
    assert v["ok"], v


def test_edited_served_receipt_fails():                                    # B4
    st = _state("qwen3_moe", 8)
    rec = _ask(st, 1, 0.7, max_tokens=6)[4]
    t = copy.deepcopy(rec)
    t["output_ids"][2] = (t["output_ids"][2] + 1) % st.model.config.vocab_size
    t["receipt_id"] = receipt._body_id(t)
    v = receipt.verify(st.model, t)
    assert not v["ok"] and v["first_bad_step"] is not None and v["first_bad_step"] <= 3


def test_no_receipt_records_nothing():                                     # B5
    st = _state("olmoe", 8)
    seen = []
    orig = st.engine.submit

    def spy(*a, **k):
        r = orig(*a, **k)
        seen.append(r)
        return r
    st.engine.submit = spy
    _, _, _, _, rec = _ask(st, 0, receipt_on=False)
    assert rec is None and seen and seen[0].record is False and seen[0].logits == []


def test_eos_answer_receipt_verifies():                                    # review: a served answer ending on EOS
    probe = _state("olmoe", 0)
    toks = _ask(probe, 0, max_tokens=8)[4]["output_ids"]
    eos = toks[2]
    k = toks.index(eos)                       # the first time the stand-in EOS appears
    for slots in (0, 8):
        st = _state("olmoe", slots)
        st.tok.eos_token_id = eos
        st.eos = [eos]
        text, finish, _, n_out, rec = _ask(st, 0, max_tokens=8)
        assert finish == "stop" and rec["decoding"]["stop"] == "eos"
        assert rec["output_ids"] == toks[:k + 1] and n_out == k
        v = receipt.verify(st.model, rec)
        assert v["ok"], v


@pytest.mark.parametrize("val,on", [(True, True), ("true", True), (1, True), (False, False), ("false", False),
                                    ("0", False), (None, False)])
def test_receipt_flag_parsing(val, on):                                    # review: "false" must not mean true
    assert server._flag(val) is on


def test_receipt_without_fingerprint_reports_weights_unchecked():          # review: no crash on a null fingerprint
    st = _state("olmoe", 0)
    st._fp = None
    rec = _ask(st, 0, max_tokens=4)[4]
    assert rec["model"]["fingerprint"] is None
    v = receipt.verify(st.model, rec, fp={"sha256": "0" * 64, "mode": "headers"})
    assert v["checks"]["weights"] is False and not v["ok"]


def test_stream_error_stays_inside_the_stream():                           # review: no second HTTP response
    import http.client
    import json
    st = _state("olmoe", 0)

    def boom(*a, **k):
        raise RuntimeError("engine exploded")
    orig = server._run
    server._run = boom
    srv = server.make_server(st, "127.0.0.1", 0)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
        c.request("POST", "/v1/completions", json.dumps({"prompt": "hi", "stream": True}),
                  {"Content-Type": "application/json"})
        r = c.getresponse()
        assert r.status == 200
        body = r.read().decode()                  # a clean chunked body: an error event, then [DONE]
        events = [ln[6:] for ln in body.splitlines() if ln.startswith("data: ")]
        assert "engine exploded" in json.loads(events[0])["error"]["message"]
        assert events[-1] == "[DONE]" and "HTTP/1.1 500" not in body
    finally:
        server._run = orig
        srv.shutdown()
        srv.server_close()
