"""OpenAI-compatible HTTP server for a loaded Vahana model (standard library only).

Endpoints: GET /health, GET /v1/models, POST /v1/completions, POST /v1/chat/completions.
Request fields: prompt | messages, max_tokens (16), temperature (0 = greedy), top_p (1), seed (0), stop (str or
list), stream (false).
v0.4-b: requests share decode steps through engine.Engine (continuous batching); every response is bit-identical to
running that request alone (v0.4-c: also for models with recurrent / linear-attention layers).

Determinism: greedy decoding is bit-exact. With temperature > 0, tokens are drawn on the host by Vahana's exact sampler
seeded by `seed`, so the same request always returns the same text on every machine.

D1 (receipts from the server): add "receipt": true to a request and the response carries "vahana_receipt", the same
vahana-receipt/1 object `vahana run --receipt` writes (in the last chunk when streaming). `vahana verify` checks it on
any machine, bit for bit, including answers produced inside a continuous batch. Requests without it record nothing.

D8 (exact logprobs): `logprobs` (completions: an int, the top-k size; chat: true plus `top_logprobs`), `logprobs_mode`
("raw_logprobs", default, or "processed_logprobs": after temperature), a prompt given as token ids, `return_token_ids`,
and on completions `echo` with logprobs (prompt logprobs; `max_tokens: 0` scores without generating, and
`vahana_completion_start: n` scores tokens from position n exactly as generation computed them, also on models with
linear-attention layers). Every logprob is the same binary64 number on every machine (vahana.logprobs). When
streaming, logprobs arrive in the last chunk.
"""
from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

from . import decode


def make_sampler(temperature: float, top_p: float, seed: int):
    """v1.2: Vahana's exact sampler (receipt.ExactSampler): a seeded sample is the same token on every machine."""
    from .receipt import make_sampler as _m
    return _m(temperature, top_p, seed)


class _State:
    def __init__(self, model, tok, name, slots=16, max_len=4096, model_dir=None, fp=None, prefix=None):
        self.model, self.tok, self.name = model, tok, name
        self.model_dir, self._fp = model_dir, fp
        from .receipt import _attention_only
        self.prefix = prefix if prefix is not None and _attention_only(model) else None   # D2: prefix.PrefixCache
        self.plock = threading.Lock()                   # PrefixCache is not thread-safe
        self._pending: set = set()
        self.lock = threading.Lock()
        self.engine = None
        from . import engine as _engine
        if slots and slots > 1:
            self.engine = _engine.make(model, slots=slots, max_len=max_len)     # None: one request at a time
        self.jobs: queue.Queue = queue.Queue()
        if self.engine is not None and self.prefix is not None:
            self.engine.prefix_store = self._store_prefix
            self._stores: queue.Queue = queue.Queue()
            threading.Thread(target=self._store_loop, daemon=True, name="vahana-prefix-store").start()
        if self.engine is not None:
            self.cv = threading.Condition()
            threading.Thread(target=self._loop, daemon=True, name="vahana-engine").start()
        eos = tok.eos_token_id
        gen_eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        ids = set()
        for e in (eos, gen_eos):
            if isinstance(e, int):
                ids.add(e)
            elif isinstance(e, (list, tuple)):
                ids.update(e)
        self.eos = sorted(ids)

    def _loop(self):
        eng = self.engine
        while True:
            with self.cv:
                while eng.idle() and self.jobs.empty():
                    self.cv.wait()
            while not self.jobs.empty():                 # D8: scoring passes run here, between decode steps
                fn, box, ev = self.jobs.get()
                try:
                    box["v"] = fn()
                except Exception as e:  # noqa: BLE001 - returned to the request thread
                    box["e"] = e
                ev.set()
            if eng.idle():
                continue
            try:
                eng.step()
            except Exception as e:  # noqa: BLE001 - end the affected requests, keep serving
                eng.fail_all(f"{type(e).__name__}: {str(e)[:300]}")

    def submit(self, ids, max_new, sampler, on_token, record_logits=False):
        r = self.engine.submit(ids, max_new, eos_token_id=self.eos, sampler=sampler, on_token=on_token,
                               record_logits=record_logits, prefix=self.lookup_prefix(ids))
        with self.cv:
            self.cv.notify()
        return r

    def _store_prefix(self, prompt, kv):
        """Engine thread, after a prefill: copy the prompt's keys/values off the device (only when this prefix is new)
        and leave the disk write to the store thread, so decoding never waits on it."""
        key = tuple(prompt[:(len(prompt) - 1) // self.prefix.block * self.prefix.block])
        if not key:
            return
        with self.plock:
            if key in self._pending or self.prefix.stored(prompt):
                return
            self._pending.add(key)
        self._stores.put((list(prompt), [(k.to("cpu", copy=True), v.to("cpu", copy=True)) for k, v in kv], key))

    def _store_loop(self):
        while True:
            prompt, kv, key = self._stores.get()
            try:
                with self.plock:
                    self.prefix.store(prompt, kv)
            except Exception:  # noqa: BLE001 - a failed store only costs a later miss
                pass
            finally:
                with self.plock:
                    self._pending.discard(key)

    def lookup_prefix(self, ids):
        """(k, kv) for a prompt from the request thread (disk reads stay off the decode loop), or None."""
        if self.prefix is None:
            return None
        t = time.perf_counter()
        with self.plock:
            t1 = time.perf_counter()
            k, kv = self.prefix.lookup(ids)
        _tlog(f"prefix lookup: waited {t1 - t:.3f}s for the lock, read {time.perf_counter() - t1:.3f}s, k={k}")
        return (k, kv) if k else None

    def exclusive(self, fn):
        """Run fn() with the model to itself: on the engine thread between steps (a GPU model must not be used from
        two threads: CUDA graph capture), or under the lock without an engine."""
        if self.engine is None:
            with self.lock:
                return fn()
        box: dict = {}
        ev = threading.Event()
        self.jobs.put((fn, box, ev))
        with self.cv:
            self.cv.notify()
        ev.wait()
        if "e" in box:
            raise box["e"]
        return box["v"]

    def fingerprint(self):
        """The weights' fingerprint for receipts, computed once (headers only: fast)."""
        if self._fp is None and self.model_dir is not None:
            from .receipt import fingerprint
            self._fp = fingerprint(self.model_dir)
        return self._fp


from .diag import tlog as _tlog  # noqa: E402


class _nolock:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _flag(v) -> bool:
    """A request flag: JSON true, a nonzero number, or the strings "true"/"1"/"yes"/"on" ("false" stays false)."""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)


def _receipt(st: _State, ids, out_ids, logits, max_tokens, sampler):
    from . import receipt as _rc
    if sampler is not None:                      # the receipt records the request's settings, not the advanced step
        sampler = _rc.ExactSampler(sampler.temperature, sampler.top_p, sampler.seed)
    res = {"ids": torch.tensor([out_ids], dtype=torch.long), "logits": logits}
    return _rc.make(st.model, None, ids, res, max_tokens, st.eos, sampler, fp=st.fingerprint(),
                    stop=_rc.stop_reason(out_ids, max_tokens, st.eos))


def _run(st: _State, text, req: dict, emit=None, info: dict | None = None):
    """Generate for one prompt (text, or a list of token ids); emit(delta_text) is called as text arrives.
    Returns (text, finish, n_in, n_out, receipt or None). `info` (optional) receives prompt_ids, token_ids (every
    generated id, EOS included) and, when info["need_logits"], logits [n, V]."""
    # Prompt ids stay on the CPU in this (request) thread: the engine thread may be capturing a CUDA graph, and any GPU
    # work from another thread during capture invalidates it (the first concurrent batch after startup failed with
    # cudaErrorStreamCaptureInvalidated). They move to the GPU only on the one-request-at-a-time path, under the lock.
    ids = torch.tensor([list(text)], dtype=torch.long) if isinstance(text, list) else \
        st.tok(text, return_tensors="pt").input_ids
    mt = req.get("max_tokens")
    max_tokens = 16 if mt is None else int(mt)
    info = info if info is not None else {}
    info["prompt_ids"] = ids[0].tolist()
    info["token_ids"], info["logits"] = [], None
    _tlog(f"request: {ids.shape[1]} prompt tokens, max_tokens {max_tokens}")
    if max_tokens <= 0:                              # D8: scoring only (echo), nothing generated
        return "", "length", ids.shape[1], 0, None
    stops = req.get("stop") or []
    stops = [stops] if isinstance(stops, str) else list(stops)
    sampler = make_sampler(float(req.get("temperature") or 0), float(req.get("top_p") or 1.0), int(req.get("seed") or 0))
    want = _flag(req.get("receipt"))
    need = want or bool(info.get("need_logits"))
    rec = None
    out_ids: list[int] = []
    state = {"text": "", "sent": 0, "finish": "length"}

    def on_token(t):
        tid = int(t[0, 0])
        if tid in st.eos:
            state["finish"] = "stop"
            return True
        out_ids.append(tid)
        state["text"] = st.tok.decode(out_ids, skip_special_tokens=True)
        for s in stops:
            k = state["text"].find(s)
            if k >= 0:
                state["text"] = state["text"][:k]
                state["finish"] = "stop"
                break
        if emit is not None and len(state["text"]) > state["sent"] and not state["text"].endswith("�"):
            emit(state["text"][state["sent"]:])
            state["sent"] = len(state["text"])
        return state["finish"] == "stop"

    if st.engine is not None:
        # The engine thread calls on_token; text goes back through a queue so a slow or closed client can never stall
        # or break the shared decode loop.
        q: queue.Queue = queue.Queue()
        user_emit, emit = emit, (lambda d: q.put(d))
        r = st.submit(ids[0].tolist(), max_tokens, sampler, lambda t: on_token(torch.tensor([[t]])),
                      record_logits=need)
        while True:
            try:
                d = q.get(timeout=0.05)
            except queue.Empty:
                if r.done.is_set() and q.empty():
                    break
                continue
            if user_emit is not None:
                user_emit(d)
        if r.error:
            raise RuntimeError(r.error)
        _tlog("request done")
        emit = user_emit
        info["token_ids"] = list(r.ids)
        if need and r.logits:
            info["logits"] = torch.stack(r.logits)
        if want:
            rec = _receipt(st, ids, list(r.ids), info["logits"], max_tokens, sampler)
    else:
        with st.lock, (st.plock if st.prefix is not None else _nolock()):
            dev = getattr(st.model, "_vahana_device", None) or next(st.model.parameters()).device
            g = decode.generate(st.model, ids.to(dev),
                                max_new_tokens=max_tokens, sampler=sampler, on_token=on_token, return_logits=need,
                                prefix_cache=st.prefix)
        info["token_ids"] = [int(t) for t in g["ids"].view(-1).tolist()]
        if need:
            lg = g["logits"]
            info["logits"] = lg.reshape(-1, lg.shape[-1])
        if want:
            rec = _receipt(st, ids, info["token_ids"], info["logits"], max_tokens, sampler)
    if emit is not None and len(state["text"]) > state["sent"]:
        emit(state["text"][state["sent"]:])
    return state["text"], state["finish"], ids.shape[1], len(out_ids), rec


def _lp_opts(req: dict, chat: bool):
    """(k, mode, temperature) when logprobs are requested, else None. Raises ValueError on bad values."""
    from .logprobs import MODES
    if chat:
        if not _flag(req.get("logprobs")):
            if req.get("top_logprobs"):
                raise ValueError("top_logprobs needs logprobs: true")
            return None
        k = int(req.get("top_logprobs") or 0)
    else:
        v = req.get("logprobs")
        if v is None or v is False:
            return None
        k = 0 if v is True else int(v)
    if not 0 <= k <= 20:
        raise ValueError("top logprobs must be between 0 and 20")
    mode = req.get("logprobs_mode") or "raw_logprobs"
    if mode not in MODES:
        raise ValueError(f"logprobs_mode must be one of {list(MODES)}")
    return k, mode, float(req.get("temperature") or 0) or None


def _piece(st, t: int) -> str:
    return st.tok.decode([int(t)], skip_special_tokens=False)


def _lp_completions(st, tokens, rows, first_none: bool = False) -> dict:
    """OpenAI completions logprobs: tokens, token_logprobs, top_logprobs, text_offset (+ Vahana's top ids)."""
    out = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": [], "vahana_top_ids": []}
    off = 0
    for i, t in enumerate(tokens):
        piece = _piece(st, t)
        out["tokens"].append(piece)
        out["text_offset"].append(off)
        off += len(piece)
        if first_none and i == 0:
            out["token_logprobs"].append(None)
            out["top_logprobs"].append(None)
            out["vahana_top_ids"].append(None)
            continue
        lp, tops = rows[i - 1 if first_none else i]
        out["token_logprobs"].append(lp)
        d = {}
        for tid, v in tops:
            d.setdefault(_piece(st, tid), v)
        out["top_logprobs"].append(d)
        out["vahana_top_ids"].append([tid for tid, _ in tops])
    return out


def _lp_chat(st, tokens, rows) -> dict:
    def ent(t, v):
        p = _piece(st, t)
        return {"token": p, "logprob": v, "bytes": list(p.encode("utf-8")), "vahana_id": int(t)}
    return {"content": [{**ent(t, lp), "top_logprobs": [ent(tid, v) for tid, v in tops]}
                        for t, (lp, tops) in zip(tokens, rows)]}


def _score_one(st, text, req, info):
    """D6: echo + logprobs + max_tokens 1 (how lm-eval scores) on an attention-only model, in ONE prefill: its rows
    give every prompt logprob and its last row the one generated token. That row is the same bits generation's
    prefill computes (rows do not depend on the query length), so the answer equals the two-pass path. None when the
    request is anything else."""
    from . import logprobs as L
    from .receipt import _attention_only
    if (req.get("max_tokens") != 1 or _flag(req.get("receipt")) or req.get("vahana_completion_start") is not None
            or req.get("stop") or not _attention_only(st.model)):
        return None
    ids = list(text) if isinstance(text, list) else st.tok(text, return_tensors="pt").input_ids[0].tolist()
    lg = st.exclusive(lambda: L.prompt_logits(st.model, ids, keep_last=True))
    last = lg[-1:]
    smp = make_sampler(float(req.get("temperature") or 0), float(req.get("top_p") or 1.0), int(req.get("seed") or 0))
    t = int(last.argmax(-1)[0]) if smp is None else int(smp(last).view(-1)[0])
    info.update(prompt_ids=ids, token_ids=[t], logits=last, prompt_rows=lg[:-1])
    eos = t in st.eos
    out = "" if eos else st.tok.decode([t], skip_special_tokens=True)
    return out, ("stop" if eos else "length"), len(ids), 0 if eos else 1, None


def _echo_rows(st, prompt, start, k, mode, temp, head=None):
    """Logprobs of prompt[1:]: prompt[1:start] from one prefill of prompt[:start], prompt[start:] as generation would
    compute them after prompt[:start] (vahana_completion_start). `head`: those prefill rows, when already computed."""
    from . import logprobs as L
    if head is None:
        head = st.exclusive(lambda: L.prompt_logits(st.model, prompt[:start]))
    rows = L.rows(head, prompt[1:start], k, mode, temp)
    if start < len(prompt):
        tail = st.exclusive(lambda: L.logits_for(st.model, prompt[:start], prompt[start:]))
        rows += L.rows(tail, prompt[start:], k, mode, temp)
    return rows


def serve(model, tok, host: str = "127.0.0.1", port: int = 8000, name: str = "vahana-model", slots: int = 16,
          max_len: int = 4096, model_dir: str | None = None, prefix_cache=None):
    st = _State(model, tok, name, slots=slots, max_len=max_len, model_dir=model_dir, prefix=prefix_cache)
    srv = make_server(st, host, port)
    mode = f"continuous batching, {st.engine.S} slots" if st.engine is not None else "one request at a time"
    print(f"vahana: serving {name} on http://{host}:{srv.server_address[1]}/v1 ({mode})", flush=True)
    srv.serve_forever()


def make_server(st: _State, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """The HTTP server for one model state (port 0 picks a free port; see srv.server_address)."""

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):          # quiet
            pass

        def _json(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok"})
            if self.path == "/v1/models":
                return self._json(200, {"object": "list", "data": [{"id": st.name, "object": "model",
                                                                     "owned_by": "vahana"}]})
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            try:
                self._post()
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:  # noqa: BLE001 - report, keep serving
                import sys
                import traceback
                print(f"vahana: 500 on {self.path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
                traceback.print_exc(file=sys.stderr)
                try:
                    self._json(500, {"error": {"message": f"{type(e).__name__}: {str(e)[:300]}"}})
                except Exception:  # noqa: BLE001
                    pass

        def _extras(self, req, lpo, echo, ids_back, info, chat) -> dict:
            """logprobs and token ids for one choice (D8)."""
            from . import logprobs as L
            ex = {}
            if ids_back:
                ex["prompt_token_ids"] = info["prompt_ids"]
                ex["token_ids"] = info["token_ids"]
            if lpo is None:
                if echo and req.get("vahana_completion_start") is not None:
                    raise ValueError("vahana_completion_start needs logprobs")
                return ex
            k, mode, temp = lpo
            toks = info["token_ids"]
            rows = L.rows(info["logits"], toks, k, mode, temp) if toks else []
            if chat:
                ex["logprobs"] = _lp_chat(st, toks, rows)
                return ex
            if echo:
                p = info["prompt_ids"]
                start = req.get("vahana_completion_start")
                start = len(p) if start is None else int(start)
                if not 1 <= start <= len(p):
                    raise ValueError("vahana_completion_start must be between 1 and the prompt length")
                prow = _echo_rows(st, p, start, k, mode, temp,
                                  head=info.get("prompt_rows") if start == len(p) else None)
                ex["logprobs"] = _lp_completions(st, p + toks, prow + rows, first_none=True)
            else:
                ex["logprobs"] = _lp_completions(st, toks, rows)
            return ex

        def _post(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError:
                return self._json(400, {"error": {"message": "invalid JSON"}})
            chat = self.path == "/v1/chat/completions"
            if self.path not in ("/v1/completions", "/v1/chat/completions"):
                return self._json(404, {"error": {"message": "not found"}})
            if chat:
                msgs = req.get("messages")
                if not isinstance(msgs, list):
                    return self._json(400, {"error": {"message": "messages must be a list"}})
                try:
                    text = st.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                except ValueError as e:              # base models without a chat template
                    return self._json(400, {"error": {"message": f"chat template unavailable: {str(e)[:200]}"}})
            else:
                text = req.get("prompt")

                def one(p):
                    return isinstance(p, str) or (isinstance(p, list) and len(p) > 0 and all(
                        type(t) is int and t >= 0 for t in p))
                if (isinstance(text, list) and text and all(isinstance(p, (str, list)) for p in text)
                        and not all(type(t) is int for t in text)):
                    if not all(one(p) for p in text):   # D6: several prompts (lm-eval sends [[ids], ...])
                        return self._json(400, {"error": {"message": "each prompt must be a string or a list of "
                                                                     "token ids"}})
                    if _flag(req.get("stream")):
                        return self._json(400, {"error": {"message": "streaming takes one prompt per request"}})
                    return self._many(req, text)
                if not one(text):
                    return self._json(400, {"error": {"message": "prompt must be a string, a list of token ids, "
                                                                 "or a list of those"}})
            try:
                lpo = _lp_opts(req, chat)
            except (TypeError, ValueError) as e:
                return self._json(400, {"error": {"message": str(e)}})
            echo = not chat and _flag(req.get("echo"))
            if req.get("max_tokens") == 0 and not echo:
                return self._json(400, {"error": {"message": "max_tokens 0 needs echo (scoring a prompt)"}})
            ids_back = _flag(req.get("return_token_ids"))
            info = {"need_logits": lpo is not None}             # streaming path; non-streaming builds its own
            rid = ("chatcmpl-" if chat else "cmpl-") + uuid.uuid4().hex[:24]
            created = int(time.time())
            obj = "chat.completion" if chat else "text_completion"
            if _flag(req.get("stream")):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()

                def send(payload):
                    data = f"data: {payload}\n\n".encode()
                    self.wfile.write(f"{len(data):x}\r\n".encode() + data + b"\r\n")
                    self.wfile.flush()

                def emit(delta):
                    ch = {"index": 0, "delta": {"content": delta}, "finish_reason": None} if chat else \
                        {"index": 0, "text": delta, "finish_reason": None}
                    send(json.dumps({"id": rid, "object": obj + ".chunk" if chat else obj, "created": created,
                                     "model": st.name, "choices": [ch]}))
                try:
                    _, finish, _, _, rec = _run(st, text, req, emit, info)
                    extra = self._extras(req, lpo, echo, ids_back, info, chat)
                except (BrokenPipeError, ConnectionResetError):
                    raise
                except Exception as e:  # noqa: BLE001 - headers are sent: report inside the stream, then end it
                    send(json.dumps({"error": {"message": f"{type(e).__name__}: {str(e)[:300]}"}}))
                    send("[DONE]")
                    self.wfile.write(b"0\r\n\r\n")
                    return
                end = {"index": 0, "delta": {}, "finish_reason": finish} if chat else \
                    {"index": 0, "text": "", "finish_reason": finish}
                last = {"id": rid, "object": obj + ".chunk" if chat else obj, "created": created,
                        "model": st.name, "choices": [end]}
                if rec is not None:
                    last["vahana_receipt"] = rec
                end.update(extra)
                send(json.dumps(last))
                send("[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                return
            try:
                choice, n_in, n_out, rec = self._choice(req, text, 0, lpo, echo, ids_back, chat)
            except ValueError as e:
                return self._json(400, {"error": {"message": str(e)}})
            body = {"id": rid, "object": obj, "created": created, "model": st.name, "choices": [choice],
                    "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}
            if rec is not None:
                body["vahana_receipt"] = rec
            self._json(200, body)

        def _choice(self, req, text, index, lpo, echo, ids_back, chat):
            info = {"need_logits": lpo is not None}
            fast = _score_one(st, text, req, info) if (echo and lpo is not None) else None
            if fast is not None:                     # D6: lm-eval's scoring call in one pass (the same bits)
                out, finish, n_in, n_out, rec = fast
            else:
                out, finish, n_in, n_out, rec = _run(st, text, req, None, info)
            if echo:
                out = (text if isinstance(text, str) else st.tok.decode(info["prompt_ids"])) + out
            if chat:
                choice = {"index": index, "message": {"role": "assistant", "content": out}, "finish_reason": finish}
            else:
                choice = {"index": index, "text": out, "finish_reason": finish}
            choice.update(self._extras(req, lpo, echo, ids_back, info, chat))
            return choice, n_in, n_out, rec

        def _many(self, req, prompts):
            """D6: a list of prompts -> one choice per prompt (choices[i].index = i), each exactly as if alone."""
            try:
                lpo = _lp_opts(req, False)
            except (TypeError, ValueError) as e:
                return self._json(400, {"error": {"message": str(e)}})
            echo = _flag(req.get("echo"))
            if req.get("max_tokens") == 0 and not echo:
                return self._json(400, {"error": {"message": "max_tokens 0 needs echo (scoring a prompt)"}})
            choices, n_in, n_out = [], 0, 0
            for i, p in enumerate(prompts):
                try:
                    c, a, b, rec = self._choice(req, p, i, lpo, echo, _flag(req.get("return_token_ids")), False)
                except ValueError as e:
                    return self._json(400, {"error": {"message": str(e)}})
                if rec is not None:
                    c["vahana_receipt"] = rec
                choices.append(c)
                n_in, n_out = n_in + a, n_out + b
            self._json(200, {"id": "cmpl-" + uuid.uuid4().hex[:24], "object": "text_completion",
                             "created": int(time.time()), "model": st.name, "choices": choices,
                             "usage": {"prompt_tokens": n_in, "completion_tokens": n_out,
                                       "total_tokens": n_in + n_out}})

    return ThreadingHTTPServer((host, port), H)
