# Serving with `vahana serve`

`vahana serve MODEL_DIR` runs an OpenAI-compatible HTTP server (`/v1/completions`, `/v1/chat/completions`,
`/v1/models`, `/health`). Every answer is the same bits the model gives when run alone, on any CPU or GPU, however
many requests share the batch.

```bash
vahana serve models/OLMoE-1B-7B-0924 --port 8000
curl http://127.0.0.1:8000/v1/completions -H "Content-Type: application/json" \
     -d '{"prompt": "The capital of France is", "max_tokens": 8}'
```

## Options

| Flag | Default | What it does |
|---|---|---|
| `--port`, `--host` | 8000, 127.0.0.1 | where to listen |
| `--name` | the directory name | the model name the API reports |
| `--slots` | 16 | requests decoded together (continuous batching). On a GPU the server uses as many as fit in free memory and says so at startup |
| `--max-len` | 4096 | tokens per slot (prompt + answer). Lower it to fit more slots on a small GPU |
| `--prefix-cache [DIR]` | off | reuse the stored attention state of prompts that start like earlier ones (system prompts, tool lists, chat history): only the new part is prefilled, with the same bits. Attention-only models |
| `--device cpu\|cuda` | cuda if present | where the non-expert weights run |
| `--gpu-budget GB` | free memory | cap the GPU memory Vahana uses |

`VAHANA_TIMING=1` prints, for each request, how long the prefix lookup and the prefill took.

## Request fields

Standard: `prompt` (a string, a list of token ids, or a list of either for several prompts) or `messages`,
`max_tokens` (16), `temperature` (0 = greedy), `top_p` (1), `seed` (0), `stop` (a string or list), `stream`,
`logprobs`, `top_logprobs`, `echo`.

Vahana's additions:

| Field | Meaning |
|---|---|
| `"receipt": true` | the response carries `vahana_receipt`, a [verifiable receipt](receipt-spec.md) of this answer; check it anywhere with `vahana verify` or `vahana check` |
| `"return_token_ids": true` | the choice carries `prompt_token_ids` and `token_ids` |
| `"logprobs_mode"` | `raw_logprobs` (default) or `processed_logprobs` ([logprobs](logprobs.md)) |
| `"vahana_completion_start": n` | with `echo` and `logprobs`: score tokens from position `n` exactly as generation computed them |

Sampling uses Vahana's exact sampler: the same `seed` gives the same tokens on every machine.

## Recipes

- **Agents and chat clients:** `--prefix-cache`, so a resent system prompt or history is not prefilled again.
- **RL rollouts:** generate with `logprobs` and `return_token_ids`, then re-score later with `echo` and
  `vahana_completion_start`; the logprobs come back bit for bit ([logprobs](logprobs.md)).
- **Evaluations:** point lm-evaluation-harness's `local-completions` backend at the server; the per-question results
  are the same on every machine ([logprobs](logprobs.md#evaluations-with-lm-evaluation-harness)).
- **Audits:** add `"receipt": true` and keep the receipts; anyone can re-check them later on their own hardware.
