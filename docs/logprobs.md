# Exact logprobs and scoring (for RL and evaluation)

Vahana returns token logprobs that are the same binary64 numbers on every CPU and GPU it runs on, and a scoring call
whose numbers equal the generation-time numbers bit for bit. A rollout sampled on one machine can be re-scored on any
other with zero train-inference mismatch from the engine. (A trainer still has to compute with the same arithmetic to
remove its own side of the mismatch.)

## From the server

`vahana serve` accepts the OpenAI fields and a few extensions:

| Field | Where | Meaning |
|---|---|---|
| `logprobs: k` | completions | logprob of every generated token and the top `k` (0 to 20) alternatives |
| `logprobs: true`, `top_logprobs: k` | chat | the same, in the chat shape (`choices[0].logprobs.content`) |
| `logprobs_mode` | both | `raw_logprobs` (default): the model's distribution. `processed_logprobs`: after dividing by `temperature` (the top-p cut is not applied) |
| `prompt: [ids]` | completions | the prompt as token ids: no re-tokenization |
| `return_token_ids: true` | both | adds `prompt_token_ids` and `token_ids` (every generated id, EOS included) to the choice |
| `echo: true` | completions | prepend the prompt; with `logprobs`, also its tokens' logprobs (the first is `null`) |
| `max_tokens: 0` | completions | with `echo`: score only, generate nothing |
| `vahana_completion_start: n` | completions | with `echo` and `logprobs`: tokens from position `n` are scored exactly as generation computed them after `prompt[:n]` |

Every token entry also carries Vahana's ids (`vahana_top_ids` for completions, `vahana_id` in chat entries), since two
ids can decode to the same text. When streaming, the logprobs (and token ids) arrive in the last chunk.

### Scoring a rollout later (the RL pattern)

```python
gen = post("/v1/completions", {"prompt": prompt_ids, "max_tokens": 256, "temperature": 1.0, "seed": 7,
                               "logprobs": 0, "return_token_ids": True})
c = gen["choices"][0]
# ... later, on any machine running Vahana with the same weights:
sc = post("/v1/completions", {"prompt": c["prompt_token_ids"] + c["token_ids"], "max_tokens": 0, "echo": True,
                              "logprobs": 0, "vahana_completion_start": len(c["prompt_token_ids"])})
assert sc["choices"][0]["logprobs"]["token_logprobs"][len(c["prompt_token_ids"]):] == c["logprobs"]["token_logprobs"]
```

`vahana_completion_start` matters for models with recurrent or linear-attention layers (Qwen3.5): their prefill
computes different bits from their step-by-step decode, so a completion is scored by replaying the decode with its
tokens forced. For attention-only models a single prefill pass already gives the decode's bits.

## From Python

```python
from vahana import logprobs
logprobs.score(model, prompt_ids, completion_ids, k=5)          # [(logprob, [(id, logprob), ...]), ...]
logprobs.log_softmax(logits_row)                                 # binary64 logprobs of one fp32 row
```

## The arithmetic

From one step's fp32 logits `l` (and, for `processed_logprobs`, the temperature `T`), in binary64 with only IEEE
basic operations and exact exponent handling, so any machine and any numpy give the same bits:

1. `x[j] = float64(l[j])`, divided by `T` for `processed_logprobs`; `m = max(x)`; `z[j] = x[j] - m`.
2. `S = texp(z[0]) + texp(z[1]) + ...`, strictly left to right, with `texp` the exact sampler's exp
   ([receipt spec, section 7](receipt-spec.md)).
3. `logprob[j] = z[j] - tlog(S)`, with `tlog` fdlibm's log algorithm (`x = 2^k (1 + f)`, `s = f / (2 + f)`, the
   7-term polynomial; error below 1 ulp).

Top-k lists are ordered by logprob, ties by ascending token id. Accuracy: within 2e-13 of fp64 `torch.log_softmax`
over vocabularies up to 151,936.
