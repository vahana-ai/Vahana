# D1: receipts from `vahana serve`

**Goal.** Until now only `vahana run --receipt` wrote receipts; the OpenAI-compatible server shared the exact sampler
but returned no proof. D1 lets any client ask the server for a receipt with its answer, so every served answer can be
checked bit for bit on another machine (`vahana verify`), including answers produced inside a continuous batch.

**API.** Add `"receipt": true` to a `/v1/completions` or `/v1/chat/completions` request. The response gets a
`vahana_receipt` object (the same `vahana-receipt/1` format as `vahana run --receipt`); a streamed response carries it
in its last chunk before `[DONE]`. Receipts also record why generation stopped (`eos`, `length`, or `client` for a
stop string), so an answer cut short by a stop string still verifies: every token it contains is checked, and only the
stopping point is the client's choice.

## Bars (pre-registered, 2026-12-01, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | Greedy and seeded-sampled requests through both endpoints return a receipt that `verify` passes | tests/test_serve_receipt.py, tiny selftest models (attention and hybrid families) |
| B2 | Under continuous batching (8 concurrent requests, mixed lengths and samplers), every receipt passes **and** has the same logits chain as the same request run alone | same test file |
| B3 | A request stopped early by a stop string returns a receipt that passes, marked `stop: client` | same test file |
| B4 | An edited served receipt (changed output token, re-hashed) fails at the edited step | same test file |
| B5 | No cost when not asked: requests without `"receipt"` record no logits | code path check in the test |
| B6 | A real model: Qwen3-30B 4-bit served on the laptop GPU, receipt verified on the laptop CPU, PASS | manual run, numbers below |

## Results (2026-12-01, laptop: Windows, AVX2, torch 2.10 CPU)

| # | Result |
|---|---|
| B1 | **Met.** 12/12 tests pass: OLMoE, Qwen3-MoE and Qwen3.5-MoE (hybrid), greedy and sampled, one request at a time and with 8 slots |
| B2 | **Met.** 8 concurrent requests (mixed lengths, greedy and sampled) in the continuous-batching engine: every receipt passes and its logits chain equals the same request run alone, for an attention family (OLMoE) and a hybrid one (Qwen3.5) |
| B3 | **Met.** A stop-string stop returns `stop: client`; its tokens are a prefix of the full answer and verify |
| B4 | **Met.** A changed output token (receipt re-hashed) fails at the changed step |
| B5 | **Met.** Without `"receipt"`, the engine records no logits |
| B6 | **Met.** (a) CPU: a real `vahana serve` process (OLMoE-1B-7B, CPU, 4 slots) answered 4 concurrent HTTP requests with receipts (greedy, sampled T = 0.8 / top-p 0.95 / seed 7, streamed, stop string); each passed `vahana verify` in a fresh process (16 tokens 4.07 s, 20 in 5.9 s, 16 in 4.03 s, 7 in 1.28 s). (b) **GPU → CPU (2026-12-02):** Qwen3-30B 4-bit served from the laptop's RTX 3050 Ti (4 GB, torch 2.11+cu128, transformers 5.20.2), 4 concurrent requests right after startup: a greedy chat answer (40 tokens), a sampled chat answer (T = 0.7, top-p 0.9, seed 42; 40 tokens), a streamed completion (32 tokens) and a stop-string completion (14 tokens, `stop: client`). All four verified bit for bit on the same laptop's **CPU**: 11.25 s, 12.18 s, 7.58 s and 5.16 s |

**A server bug found and fixed on the way (it predates D1).** On the GPU, the first batch of concurrent requests after
startup failed with HTTP 500 `cudaErrorStreamCaptureInvalidated`: each request's handler thread copied its prompt ids
to the GPU while the engine thread was capturing its first CUDA graph, and GPU work from another thread during capture
invalidates it. Later batches worked, which is why it went unnoticed. Prompt ids now stay on the CPU in the request
thread (the engine takes a list anyway). Reproduced twice before the fix (all 3 requests failed); after it, the same
first batch of 4 succeeded and verified.

The full CPU test list (CI's 20 files plus this one) passes: 166 passed, 56 skipped (GPU-only).

**What a receipt proves for a served answer.** These weights compute exactly these tokens for this prompt and these
settings, step by step, on any machine. A `client` stop means the answer was cut short by the caller's stop string:
every token it contains is checked; the stopping point itself is the client's choice, not something the model
computed. As before, a receipt is not signed: it doesn't prove which server produced it.
