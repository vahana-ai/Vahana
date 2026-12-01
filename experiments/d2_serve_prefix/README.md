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

## Results (2026-12-02, laptop: Windows, RTX 3050 Ti 4 GB, 16 GB RAM)

| # | Result |
|---|---|
| B1 | **Met.** olmoe, deepseek_v3 (MLA) and gpt_oss (sliding window + sinks), one request at a time and 8 concurrent: with the cache on, every response (tokens, logprobs, receipt logits chain) equals the cache-off response, on the first pass (prefixes being stored) and on a second pass that hits 288- and 704-token prefixes (tests/test_serve_prefix.py) |
| B2 | **Missed (median 3.67 s; bar ≤ 2 s), though a hit is 4–5× faster than a miss.** Qwen3-30B 4-bit served on the RTX 3050 Ti, 2,048-token stored prefix + 40 new tokens, `max_tokens: 1`. Alternating misses and hits: median 4.57 s with a hit vs 18.72 s without (ttft_alternating.json). Hits back to back, then misses: 4.44 s vs 19.02 s, and again with timing on: **3.67 s vs 19.40 s** (ttft_blocked.json). The timing lines (`VAHANA_TIMING=1`) show where a hit's time goes: the prefix read takes 0.01 s and never waits for the lock; the engine's prefill of the 40 new tokens on top of the loaded prefix takes 2.8 to 6.1 s. Forty tokens route to most of the 128 experts in each of the 48 layers, so even this short prefill reads most of the 14.3 GB of 4-bit experts, which do not fit in the laptop's 16 GB of RAM beside the server and page in from disk. The same hit through `vahana run`'s path in one process today takes 2.4 to 3.3 s (the engine path 2.3 to 2.4 s), against 1.5 to 1.7 s when 1.3 measured it on a quieter machine: the server adds nothing measurable to a hit; the laptop's memory sets the time |
| B3 | **Met, with a weaker check than written.** Concurrent requests sharing a 300-token system prompt are exact and later lookups hit the stored 288-token prefix. "Written once" is enforced in code (a prefix already stored, or with a store pending, is skipped) but the test only checks that there are no more files than requests; the stall run below wrote exactly one file per distinct prompt (6 for 6) |
| B4 | **Met.** OLMoE, a 300-token streamed answer while 6 requests with new 1,100-token prompts arrive: p95 gap between streamed tokens (a step time seen from the client) 99.4 ms with the cache off, 106.2 ms with it on and storing every prompt (6 files, 768 MB): 1.07× (bar ≤ 1.5×) (stall.json) |

**What this supports saying:** `vahana serve --prefix-cache` gives agents and chat clients the same bits with or
without the cache, cuts time to first token for a repeated 2,048-token prefix on Qwen3-30B on a 4 GB laptop GPU from
about 19 s to about 4 s, and writes prefixes without slowing other requests. On a machine whose RAM holds the experts
the follow-up is faster (1.5 to 2.4 s measured in-process); the 2 s bar is not met on this laptop.
