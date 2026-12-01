# D2: the prefix cache in `vahana serve`

**Why.** Agents and coding tools send the same long system prompt, tool list or document on every call, and chat
clients resend the whole history each turn. `vahana run --prefix-cache` (1.3) already reuses a stored prefix's keys
and values and prefills only the new part, with the same bits; the server, where those clients connect, did not.

**Design.** `vahana serve --prefix-cache [DIR]`. A request thread looks its prompt up before submitting it (disk reads
never block the shared decode loop); the engine admits a request with a hit through a single-request prefill of only
the new tokens on top of the loaded prefix, then copies its keys and values into its batch row as for any request.
Prefixes are stored in a background thread after admission (copied off the GPU first), so writing them never stalls
other requests. Attention-only models; models with recurrent layers are served as before.

## Bars (pre-registered, 2026-12-02, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | With the cache on, every response is bit-identical to the cache off (tokens, logprobs, receipt logits chains), for prompts that share 256 to 1,024-token prefixes, greedy and sampled, solo and 8 concurrent, on olmoe, deepseek_v3 (MLA) and gpt_oss (sliding window + sinks) | tests/test_serve_prefix.py |
| B2 | Laptop, Qwen3-30B 4-bit served on the RTX 3050 Ti: a follow-up request repeating a 2,048-token prefix with 40 new tokens gets its first token in ≤ 2 s (median of 5), against the same request without the cache | run below |
| B3 | 8 concurrent requests sharing one system prompt: all exact (B1), the prefix is written once, and later requests hit it | tests/test_serve_prefix.py |
| B4 | Storing a prefix does not stall decoding: during stores, other requests' decode step time p95 stays within 1.5× of the no-store p95 (laptop, OLMoE) | run below |
