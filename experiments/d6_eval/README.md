# D6: evaluation scores that are the same on every machine

**Why.** Benchmark numbers for the same model and harness differ between papers, leaderboards and a team's own runs,
partly because the engine's arithmetic changes with the GPU, the batch size and the library versions (a 2024 study of
lm-eval reproducibility lists the inference implementation among the causes). Vahana's logits and logprobs are the
same on every CPU and GPU, so an evaluation served by Vahana should give the same per-question results, and therefore
the same score to the last digit, on a laptop CPU, a laptop GPU or a datacenter GPU.

**How.** No adapter: lm-evaluation-harness's `local-completions` backend talks to `vahana serve` as it would to any
OpenAI-compatible server (D8 added the echo + logprobs scoring it uses). `vahana serve` accepts the list-of-prompts
form lm-eval sends.

## Bars (pre-registered, 2026-12-02, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | lm-eval 0.4.13 `local-completions` (token-id requests, unmodified) runs against `vahana serve` for a loglikelihood task (arc_easy, 200 questions) and a generation task (gsm8k, 30 questions, greedy) with OLMoE-1B-7B | run below |
| B2 | Served from the laptop CPU and from its RTX 3050 Ti, every per-question record (each choice's loglikelihood and greedy flag; each generated answer) is identical, so the scores are identical to the last digit | run below (sample hashes) |
| B3 | Concurrency changes nothing: lm-eval with 4 concurrent requests gives the same per-question records as 1 at a time | run below |

## Results

Pending. A first full run (2026-12-02) was stopped after about three hours, partway through the first of three
passes, to free the laptop for the 1.5.0 release: on this 16 GB laptop every OLMoE scoring request pages experts in
from disk (about 5 s per request, roughly 2,600 requests in all). It will be rerun with the protocol above, unchanged.
What already holds: lm-eval 0.4.13 runs against `vahana serve` unmodified (a 30-question arc_easy check: accuracy
0.70), and the server's one-pass scoring equals the generate-then-score path in every token and logprob
(tests/test_logprobs.py).
