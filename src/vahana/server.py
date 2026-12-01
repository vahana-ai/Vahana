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
    def __init__(self, model, tok, name, slots=16, max_len=4096, model_dir=None, fp=None):
        self.model, self.tok, self.name = model, tok, name
        self.model_dir, self._fp = model_dir, fp
        self.lock = threading.Lock()
        self.engine = None
        from . import engine as _engine
        if slots and slots > 1:
            self.engine = _engine.make(model, slots=slots, max_len=max_len)     # None: one request at a time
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
                while eng.idle():
                    self.cv.wait()
            try:
                eng.step()
            except Exception as e:  # noqa: BLE001 - end the affected requests, keep serving
                eng.fail_all(f"{type(e).__name__}: {str(e)[:300]}")

    def submit(self, ids, max_new, sampler, on_token, record_logits=False):
        r = self.engine.submit(ids, max_new, eos_token_id=self.eos, sampler=sampler, on_token=on_token,
                               record_logits=record_logits)
        with self.cv:
            self.cv.notify()
        return r

    def fingerprint(self):
        """The weights' fingerprint for receipts, computed once (headers only: fast)."""
        if self._fp is None and self.model_dir is not None:
            from .receipt import fingerprint
            self._fp = fingerprint(self.model_dir)
        return self._fp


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


def _run(st: _State, text: str, req: dict, emit=None):
    """Generate for one prompt; emit(delta_text) is called as text arrives.
    Returns (text, finish, n_in, n_out, receipt or None)."""
    # Prompt ids stay on the CPU in this (request) thread: the engine thread may be capturing a CUDA graph, and any GPU
    # work from another thread during capture invalidates it (the first concurrent batch after startup failed with
    # cudaErrorStreamCaptureInvalidated). They move to the GPU only on the one-request-at-a-time path, under the lock.
    ids = st.tok(text, return_tensors="pt").input_ids
    max_tokens = int(req.get("max_tokens") or 16)
    stops = req.get("stop") or []
    stops = [stops] if isinstance(stops, str) else list(stops)
    sampler = make_sampler(float(req.get("temperature") or 0), float(req.get("top_p") or 1.0), int(req.get("seed") or 0))
    want = _flag(req.get("receipt"))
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
                      record_logits=want)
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
        emit = user_emit
        if want:
            rec = _receipt(st, ids, list(r.ids), torch.stack(r.logits), max_tokens, sampler)
    else:
        with st.lock:
            dev = getattr(st.model, "_vahana_device", None) or next(st.model.parameters()).device
            g = decode.generate(st.model, ids.to(dev),
                                max_new_tokens=max_tokens, sampler=sampler, on_token=on_token, return_logits=want)
        if want:
            lg = g["logits"]
            rec = _receipt(st, ids, [int(t) for t in g["ids"].view(-1).tolist()], lg.reshape(-1, lg.shape[-1]),
                           max_tokens, sampler)
    if emit is not None and len(state["text"]) > state["sent"]:
        emit(state["text"][state["sent"]:])
    return state["text"], state["finish"], ids.shape[1], len(out_ids), rec


def serve(model, tok, host: str = "127.0.0.1", port: int = 8000, name: str = "vahana-model", slots: int = 16,
          max_len: int = 4096, model_dir: str | None = None):
    st = _State(model, tok, name, slots=slots, max_len=max_len, model_dir=model_dir)
    srv = make_server(st, host, port)
    mode = f"continuous batching, {slots} slots" if st.engine is not None else "one request at a time"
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
                try:
                    self._json(500, {"error": {"message": f"{type(e).__name__}: {str(e)[:300]}"}})
                except Exception:  # noqa: BLE001
                    pass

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
                if not isinstance(text, str):
                    return self._json(400, {"error": {"message": "prompt must be a string (one prompt per request)"}})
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
                    _, finish, _, _, rec = _run(st, text, req, emit)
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
                send(json.dumps(last))
                send("[DONE]")
                self.wfile.write(b"0\r\n\r\n")
                return
            out, finish, n_in, n_out, rec = _run(st, text, req)
            choice = {"index": 0, "message": {"role": "assistant", "content": out}, "finish_reason": finish} \
                if chat else {"index": 0, "text": out, "finish_reason": finish}
            body = {"id": rid, "object": obj, "created": created, "model": st.name, "choices": [choice],
                    "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}}
            if rec is not None:
                body["vahana_receipt"] = rec
            self._json(200, body)

    return ThreadingHTTPServer((host, port), H)
