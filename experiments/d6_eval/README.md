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
