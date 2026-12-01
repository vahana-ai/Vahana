# D8: exact logprobs for RL rollouts

**Why.** Reinforcement learning on language models samples rollouts with an inference engine and scores them with a
trainer; when the two disagree on a token's probability, training can collapse (2026 work treats this
train-inference mismatch as a first-class failure mode and corrects it with importance ratios or MoE router replay,
which shrinks the gap but does not close it). RL stacks also break on re-tokenization, so they pass token ids, not
text. Vahana computes the same logits on every CPU and GPU, so it can return logprobs that any other machine
reproduces exactly, and a scoring call whose numbers equal the generation-time numbers bit for bit.

**What ships.**
- `vahana serve`: OpenAI-compatible `logprobs` (completions: `logprobs: k`; chat: `logprobs: true, top_logprobs: k`),
  `logprobs_mode` (`raw_logprobs`, the model's distribution; or `processed_logprobs`, after temperature), prompts as
  token ids, `return_token_ids`, and `echo` with logprobs for teacher-forced scoring, with `vahana_completion_start`
  to mark where a completion begins.
- `vahana.logprobs`: the exact log-softmax (IEEE basic operations only, a fixed summation order) and `score(model,
  prompt_ids, completion_ids)`, which reproduces generation-time logprobs for every model kind, including models with
  linear-attention layers, whose plain prefill computes different bits from their decode.

## Bars (pre-registered, 2026-12-02, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | For every generated token, the logprob the server returned equals `score()` on the same prompt and completion, bit for bit: attention (olmoe, deepseek_v3) and linear-attention (Qwen3.5) models, greedy and sampled, solo and inside an 8-request continuous batch | tests/test_logprobs.py |
| B2 | The same requests give bit-identical logprobs (and top-k lists) on the laptop CPU and its RTX 3050 Ti for the six canary families | run below (CUDA env) |
| B3 | The exact log-softmax is accurate: max abs error ≤ 1e-12 against fp64 `torch.log_softmax` over 1,000 random rows (vocab up to 151,936, logits scales 0.01 to 100) | tests/test_logprobs.py |
| B4 | Responses parse with the official `openai` Python client (completions and chat, logprobs and top_logprobs, streaming and not), and the token ids returned round-trip: sending them back as the prompt gives the same answer | tests/test_logprobs.py |
| B5 | Asking for logprobs (top 5) costs ≤ 5% of decode speed for OLMoE-1B-7B served on the laptop GPU (median of alternating runs) | run below |

## Results (2026-12-02, laptop: Windows, torch 2.10 CPU + transformers 5.13; CUDA env torch 2.11 + transformers 5.20)

| # | Result |
|---|---|
| B1 | **Met.** For olmoe, deepseek_v3 and Qwen3.5, solo (one request at a time) and with 8 concurrent requests in the continuous batch, greedy and sampled: every returned logprob and top-3 list equals `logprobs.score()` on the returned prompt and token ids, bit for bit. Re-scoring a finished rollout through the server (`echo`, `max_tokens: 0`, `vahana_completion_start`) returns the generation-time logprobs exactly, on the hybrid Qwen3.5 too (tests/test_logprobs.py) |
| B2 | **Met.** On the laptop CPU and the RTX 3050 Ti, all six canary families give identical logprobs and top-5 lists for greedy and sampled generations, and scoring equals generation on both devices (cpu_gpu.json) |
| B3 | **Met.** Max abs error 2.0e-13 against fp64 `torch.log_softmax` over 1,000 rows (vocab 2 to 151,936, logit scales 0.01 to 100); `tlog` within 2.1e-16 relative of libm `log` from e^-700 to e^700 |
| B4 | **Met.** The official `openai` client (2.36) parses completions and chat responses with logprobs and top_logprobs, streaming and not; token ids sent back as the prompt give the same tokens and logprobs |
