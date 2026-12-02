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

## Results (2026-12-02; laptop: Windows, RTX 3050 Ti 4 GB, 16 GB RAM; server: Linux, NVIDIA H100 NVL; Vahana 1.5.0, torch 2.11.0+cu128, transformers 5.20.2 on both)

| # | Result |
|---|---|
| B1 | **Met.** lm-eval 0.4.13 `local-completions`, unmodified, ran against `vahana serve` (OLMoE-1B-7B): arc_easy, 200 questions, acc 0.750 (acc_norm 0.735); gsm8k, 30 questions, greedy generation, exact match 0.167 (5 of 30) |
| B2 | **Met.** Laptop GPU and laptop CPU: every per-question record identical (all 800 arc_easy choice loglikelihoods and greedy flags, all 30 gsm8k answers word for word); record hashes `a5fc4d02176154209b5a796c` (arc_easy) and `fae929b41df3cd24b048ae9a` (gsm8k) on both (results.json) |
| B3 | **Met.** The GPU with 4 concurrent requests gives the same two hashes: 0 records differ |

**Beyond the bars: a datacenter GPU.** The GPU pass on a server with an NVIDIA H100 NVL, with Vahana 1.5.0 installed
from PyPI, gives the same two hashes (results_h100.json, results_h100_records.json): the same evaluation, question by
question, on a laptop CPU, a laptop GPU and an H100. Times: arc_easy 2,287 s on the laptop GPU (its experts page in
from disk; 16 GB of RAM) and 125 s on the H100; gsm8k 625 s and 38 s.

A first run was stopped partway for the 1.5.0 release; this is the full rerun with the protocol above, unchanged.

**What this supports saying:** with Vahana, an evaluation score is a property of the model and the harness, not of
the machine: the same per-question results on a laptop CPU, a laptop GPU and an H100, and with concurrent requests.
