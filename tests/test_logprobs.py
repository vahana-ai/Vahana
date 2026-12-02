"""D8: exact logprobs from `vahana serve`, token-id prompts, and teacher-forced scoring.

B1 served logprobs == logprobs.score() bit for bit (attention, MLA, linear attention; greedy and sampled; solo and in a
continuous batch); B3 the exact log-softmax against fp64 torch; B4 the official openai client parses every shape and
returned token ids round-trip. (B2, CPU vs GPU, and B5, overhead, are runs in experiments/d8_logprobs.)"""
import http.client
import json
import threading

import numpy as np
import pytest
import torch

from vahana import logprobs as L
from vahana import loader, selftest, server


class _Tok:
    def __init__(self, vocab):
        self.vocab, self.eos_token_id = vocab, None

    def __call__(self, text, return_tensors="pt"):
        ids = [(7 * ord(c) + 3 * i) % (self.vocab - 1) + 1 for i, c in enumerate(text)]

        class _O:
            input_ids = torch.tensor([ids], dtype=torch.long)
        return _O()

    def decode(self, ids, skip_special_tokens=True):
        return "".join(f"<{int(t)}>" for t in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return "".join(f"{m['role']}:{m['content']};" for m in msgs) + "assistant:"


_models = {}


def _model(fam):
    if fam not in _models:
        cfg, m = selftest.build(fam)
        _models[fam] = (cfg, loader.prepare(m)[0])
    return _models[fam]


class _Server:
    def __init__(self, fam, slots):
        cfg, m = _model(fam)
        self.st = server._State(m, _Tok(cfg.vocab_size), "tiny", slots=slots, max_len=256)
        self.srv = server.make_server(self.st, "127.0.0.1", 0)
        self.port = self.srv.server_address[1]
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def post(self, path, body):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        c.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
        r = c.getresponse()
        return r.status, json.loads(r.read() or b"{}")

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def srv(request):
    s = _Server(*request.param)
    yield s
    s.close()


PROMPTS = ["the quick brown fox", "exact logprobs on any machine", "rl rollouts", "zz top", "mixture of experts",
           "bit for bit", "a", "teacher forcing"]


def _req(i, temp):
    return {"prompt": PROMPTS[i % len(PROMPTS)], "max_tokens": 4 + i % 3, "temperature": temp, "top_p": 0.9,
            "seed": 3 + i, "logprobs": 3, "return_token_ids": True}


# ----------------------------------------------------------------------------------------------------------- B1
@pytest.mark.parametrize("srv", [(f, s) for f in ("olmoe", "deepseek_v3", "qwen3_5_moe_text") for s in (0, 8)],
                         indirect=True, ids=lambda p: f"{p[0]}-slots{p[1]}")
def test_served_logprobs_equal_score(srv):
    out = [None] * 8

    def go(i):
        out[i] = srv.post("/v1/completions", _req(i, 0.8 if i % 2 else 0.0))
    th = [threading.Thread(target=go, args=(i,)) for i in range(8)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    for i, (code, body) in enumerate(out):
        assert code == 200, body
        ch = body["choices"][0]
        lp = ch["logprobs"]
        want = L.score(srv.st.model, ch["prompt_token_ids"], ch["token_ids"], 3)
        assert lp["token_logprobs"] == [w[0] for w in want], i
        assert lp["vahana_top_ids"] == [[t for t, _ in w[1]] for w in want], i
        assert all(abs(sum(np.exp(list(d.values())))) <= 1.0 + 1e-12 for d in lp["top_logprobs"])
        assert len(lp["tokens"]) == len(ch["token_ids"]) == body["usage"]["completion_tokens"]


@pytest.mark.parametrize("srv", [("qwen3_5_moe_text", 8), ("olmoe", 8)], indirect=True, ids=lambda p: p[0])
def test_echo_scoring_reproduces_generation(srv):
    """The RL use: score a rollout later (max_tokens 0, echo) and get the generation-time logprobs back exactly."""
    code, gen = srv.post("/v1/completions", {**_req(1, 0.9), "max_tokens": 6})
    ch = gen["choices"][0]
    p, c = ch["prompt_token_ids"], ch["token_ids"]
    code, sc = srv.post("/v1/completions", {"prompt": p + c, "max_tokens": 0, "echo": True, "logprobs": 3,
                                            "vahana_completion_start": len(p)})
    assert code == 200, sc
    lp = sc["choices"][0]["logprobs"]
    assert lp["token_logprobs"][0] is None and len(lp["token_logprobs"]) == len(p) + len(c)
    assert lp["token_logprobs"][len(p):] == ch["logprobs"]["token_logprobs"]
    assert lp["vahana_top_ids"][len(p):] == ch["logprobs"]["vahana_top_ids"]


@pytest.mark.parametrize("srv", [("olmoe", 0)], indirect=True)
def test_processed_mode_and_errors(srv):
    code, b = srv.post("/v1/completions", {**_req(2, 0.7), "logprobs_mode": "processed_logprobs"})
    ch = b["choices"][0]
    want = L.score(srv.st.model, ch["prompt_token_ids"], ch["token_ids"], 3, "processed_logprobs", 0.7)
    assert ch["logprobs"]["token_logprobs"] == [w[0] for w in want]
    assert srv.post("/v1/completions", {**_req(2, 0.7), "logprobs": 21})[0] == 400
    assert srv.post("/v1/completions", {**_req(2, 0.7), "logprobs_mode": "raw_logits"})[0] == 400
    assert srv.post("/v1/completions", {"prompt": "x", "max_tokens": 0})[0] == 400
    assert srv.post("/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 0, "echo": True, "logprobs": 1,
                                        "vahana_completion_start": 9})[0] == 400
    assert srv.post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                                             "top_logprobs": 2})[0] == 400


# ----------------------------------------------------------------------------------------------------------- B3
def test_log_softmax_accuracy():
    rs = np.random.RandomState(1)
    worst = 0.0
    for i in range(1000):
        V = int(rs.choice([2, 17, 512, 4096, 32000, 50304, 151936] if i % 10 == 0 else [2, 17, 512, 4096]))
        row = (rs.standard_normal(V) * rs.choice([0.01, 1, 10, 100])).astype(np.float32)
        a = L.log_softmax(row)
        b = torch.log_softmax(torch.from_numpy(row).double(), -1).numpy()
        worst = max(worst, float(np.abs(a - b).max()))
    assert worst <= 1e-12, worst


def test_tlog_close_to_libm():
    x = np.exp(np.linspace(-700, 700, 20001))
    rel = np.abs(L.tlog(x) - np.log(x)) / np.maximum(np.abs(np.log(x)), 1e-300)
    assert float(rel.max()) < 5e-16


def test_top_ties_by_token_id():
    lp = np.array([-1.0, -0.5, -0.5, -2.0, -0.5])
    assert [t for t, _ in L.top(lp, 2)] == [1, 2]
    assert [t for t, _ in L.top(lp, 4)] == [1, 2, 4, 0]


# ----------------------------------------------------------------------------------------------------------- B4
@pytest.mark.parametrize("srv", [("olmoe", 8)], indirect=True)
def test_openai_client_parses_everything(srv):
    openai = pytest.importorskip("openai")
    cl = openai.OpenAI(base_url=f"http://127.0.0.1:{srv.port}/v1", api_key="none")
    r = cl.completions.create(model="tiny", prompt="hello there", max_tokens=5, logprobs=2, temperature=0)
    assert len(r.choices[0].logprobs.token_logprobs) == 5 and len(r.choices[0].logprobs.top_logprobs[0]) <= 2
    r = cl.chat.completions.create(model="tiny", messages=[{"role": "user", "content": "hi"}], max_tokens=4,
                                   logprobs=True, top_logprobs=3, temperature=0.7, top_p=0.9, seed=5)
    c = r.choices[0].logprobs.content
    assert len(c) == 4 and len(c[0].top_logprobs) == 3 and c[0].bytes == list(c[0].token.encode())
    s = cl.chat.completions.create(model="tiny", messages=[{"role": "user", "content": "hi"}], max_tokens=4,
                                   logprobs=True, top_logprobs=1, stream=True)
    chunks = list(s)
    assert chunks[-1].choices[0].logprobs is not None and len(chunks[-1].choices[0].logprobs.content) == 4
    s = cl.completions.create(model="tiny", prompt="hello", max_tokens=3, logprobs=1, stream=True)
    assert list(s)[-1].choices[0].logprobs.token_logprobs


@pytest.mark.parametrize("srv", [("qwen3_5_moe_text", 8)], indirect=True)
def test_token_ids_round_trip(srv):
    code, a = srv.post("/v1/completions", {**_req(4, 0.6), "max_tokens": 5})
    ch = a["choices"][0]
    code, b = srv.post("/v1/completions", {**_req(4, 0.6), "prompt": ch["prompt_token_ids"], "max_tokens": 5})
    assert code == 200
    assert b["choices"][0]["token_ids"] == ch["token_ids"]
    assert b["choices"][0]["logprobs"]["token_logprobs"] == ch["logprobs"]["token_logprobs"]


@pytest.mark.parametrize("srv", [("olmoe", 8)], indirect=True)
def test_list_of_prompts_like_lm_eval(srv):
    """D6: lm-eval's local-completions sends {"prompt": [[ids], ...], "echo": true, "logprobs": 1, "max_tokens": 1}."""
    p1, p2 = [5, 17, 42, 99, 3], [250, 7, 64, 11]
    body = {"temperature": 0, "max_tokens": 1, "logprobs": 1, "echo": True, "seed": 1234}
    code, many = srv.post("/v1/completions", {**body, "prompt": [p1, p2]})
    assert code == 200 and [c["index"] for c in many["choices"]] == [0, 1]
    for i, p in enumerate((p1, p2)):
        code, one = srv.post("/v1/completions", {**body, "prompt": p})
        a, b = many["choices"][i]["logprobs"], one["choices"][0]["logprobs"]
        assert a["token_logprobs"] == b["token_logprobs"] and len(a["token_logprobs"]) == len(p) + 1
        assert a["top_logprobs"] == b["top_logprobs"]
    assert srv.post("/v1/completions", {**body, "prompt": [p1, []]})[0] == 400
    assert srv.post("/v1/completions", {**body, "prompt": [p1, p2], "stream": True})[0] == 400


@pytest.mark.parametrize("srv", [(f, 8) for f in ("olmoe", "deepseek_v3", "gpt_oss")], indirect=True,
                         ids=lambda p: p[0])
@pytest.mark.parametrize("temp", [0.0, 0.9])
def test_one_pass_scoring_equals_two_pass(srv, temp):
    """lm-eval's scoring call is answered in one prefill; it must equal the generate-then-score path ("receipt"
    forces that path) in every token, logprob and top list."""
    for p in ([5, 17, 42, 99, 3, 250], [7, 8], [300, 1, 1, 1, 2, 2, 9, 41, 77, 12]):
        body = {"prompt": p, "temperature": temp, "top_p": 0.9, "seed": 5, "max_tokens": 1, "logprobs": 3,
                "echo": True, "return_token_ids": True}
        _, fast = srv.post("/v1/completions", body)
        _, slow = srv.post("/v1/completions", {**body, "receipt": True})
        a, b = fast["choices"][0], slow["choices"][0]
        assert a["token_ids"] == b["token_ids"] and a["text"] == b["text"] and a["finish_reason"] == b["finish_reason"]
        assert a["logprobs"] == b["logprobs"]
        assert fast["usage"] == slow["usage"]
