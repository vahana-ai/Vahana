# `vahana-receipt/1`: the receipt format

Status: **stable** (since Vahana 1.2; the `decoding.stop` field since 1.4.1). Changes that would make an existing
receipt fail are a new format string (`vahana-receipt/2`), never an edit to this one.

A receipt records one generation: what was asked (prompt token ids, decoding settings, which weights) and what came
back (the output token ids and a SHA-256 digest of every step's logits). Anyone who can compute the same logits can
check it, on any hardware, with no tolerance. Vahana computes them with one canonical arithmetic, so its CPUs and GPUs
all qualify; another engine qualifies if its logits are bit-identical.

This document is enough to write a producer or a checker without reading Vahana's code. The words MUST, SHOULD and MAY
are used as in RFC 2119.

- Machine-readable schema: [`receipt-1.schema.json`](../src/vahana/schemas/receipt-1.schema.json) (JSON Schema 2020-12)
- Standalone checker (Python standard library only): [`receipt_check.py`](../src/vahana/receipt_check.py), also
  `vahana check RECEIPT [--logits FILE]`
- Test vectors: [`tests/vectors/receipt-1/`](../tests/vectors/receipt-1/) (valid receipts, their logits, and damaged
  copies with the verdict each must get)

## 1. Example

```json
{
 "format": "vahana-receipt/1",
 "model": {"type": "qwen3_moe", "fingerprint": {"sha256": "3f0c…", "mode": "headers", "files": 16, "bytes": 17312093696}},
 "prompt_ids": [151644, 872, 198, 3838],
 "decoding": {"max_new_tokens": 64, "eos_token_id": [151643, 151645],
              "sampler": "vahana-exact-sampler/1", "temperature": 0.7, "top_p": 0.9, "seed": 11, "stop": "eos"},
 "output_ids": [40, 1079, 264, 151645],
 "logits": {"dtype": "float32", "rows": 4, "chain": "9b1e…", "steps": ["5d0c2a9e1f3b4c7d", "…", "…", "…"]},
 "produced_on": {"vahana": "1.4.2", "transformers": "5.20.2", "torch": "2.11.0+cu128", "device": "cuda:0",
                 "platform": "linux", "machine": "x86_64", "isa": "avx512", "gpu": "NVIDIA H100 80GB HBM3"},
 "receipt_id": "c41f…"
}
```

## 2. Fields

| Field | Type | Meaning |
|---|---|---|
| `format` | string | MUST be `"vahana-receipt/1"`. |
| `model.type` | string | The model's architecture name (Hugging Face `model_type` of the text model, e.g. `qwen3_moe`). |
| `model.fingerprint` | object or null | Which weights (section 5). `null` means the receipt does not name its weights; a checker MUST then report the weights as unconfirmed. |
| `prompt_ids` | array of integers ≥ 0 | The prompt as token ids, after any chat template. At least one. |
| `decoding.max_new_tokens` | integer ≥ 1 | The generation limit. |
| `decoding.eos_token_id` | integer, array of integers (sorted ascending), or null | Tokens that end generation. An empty set when null. |
| `decoding.sampler` | string | `"greedy"` or `"vahana-exact-sampler/1"` (section 7). |
| `decoding.temperature`, `decoding.top_p`, `decoding.seed` | number, number, integer | Present exactly when `sampler` is `vahana-exact-sampler/1`. `temperature` > 0, 0 < `top_p` ≤ 1. |
| `decoding.stop` | `"eos"`, `"length"` or `"client"` | Optional. Why generation ended (section 8). Receipts made before 1.4.1 have no `stop`. |
| `output_ids` | array of integers ≥ 0 | The generated tokens, including a final end-of-sequence token if one was generated. At least one. |
| `logits.dtype` | string | MUST be `"float32"`. |
| `logits.rows` | integer | MUST equal the length of `output_ids`. |
| `logits.steps` | array of strings | One per output token: the first 16 lowercase hex characters of that step's digest (section 6). |
| `logits.chain` | string | 64 lowercase hex characters: the chain over the full digests (section 6). |
| `produced_on` | object | Where it was produced (Vahana version, device, platform, …). Informational: a checker MUST NOT reject a receipt for its contents. It never contains a host name. |
| `receipt_id` | string | 64 lowercase hex characters (section 4). |

Producers MUST NOT add other top-level fields or other `decoding` fields: they would change what the receipt claims
without a checker knowing. Checkers SHOULD reject unknown fields there. `model.fingerprint` and `produced_on` MAY carry
extra keys.

## 3. What step *i* means

Output token *i* (0-based) was chosen from the logits of step *i*: the model's fp32 logits for the next token after
`prompt_ids + output_ids[:i]`, one row of `V` values where `V` is the model's vocabulary size (the full row, no
truncation). Logits are rounded to IEEE-754 binary32 if the engine computed them wider.

## 4. `receipt_id`

`receipt_id` = lowercase hex SHA-256 of the UTF-8 bytes of the receipt **without** its `receipt_id` key, serialized as
canonical JSON:

- object keys sorted by Unicode code point, at every level;
- no whitespace: `,` between items and `:` after keys, nothing else;
- strings: `"` and `\` escaped as `\"` and `\\`; `\b \f \n \r \t` for those characters; other characters below
  U+0020 and every character above U+007E as `\u` + 4 lowercase hex digits (characters above U+FFFF as a UTF-16
  surrogate pair);
- integers in plain decimal;
- non-integer numbers (`temperature`, `top_p`, and any float in `produced_on` or `fingerprint`) as the shortest
  decimal that reads back to the same binary64, always with a `.` or an exponent: positional when the decimal
  exponent is in [-4, 16) (`0.7`, `1.0`, `0.0001`), otherwise `d.ddde±XX` with at least two exponent digits
  (`1e-05`, `1e+16`). This is Python's `repr(float)`; note `1.0`, not `1`. `temperature` and `top_p` MUST be written
  as floats in this form even when they are whole numbers.

This is Python's `json.dumps(body, sort_keys=True, separators=(",", ":"))` (default `ensure_ascii=True`). A receipt
whose id does not match has been edited after it was made, and fails.

## 5. Fingerprint

`{"sha256": hex64, "mode": "headers" | "full", "files": n, "bytes": total}` over the model directory:

1. SHA-256 state, fed `b"config.json\0"` + the bytes of `config.json`;
2. for every `*.safetensors` file, in Unicode code-point order of its name: `"\0{name}\0{size}\0"` (UTF-8, size in decimal bytes),
   then either the file's JSON header (`mode: "headers"`: the 8-byte little-endian length *n*, not fed, then the *n*
   header bytes) or every byte of the file (`mode: "full"`).

`headers` mode names the weights (tensor names, shapes, dtypes, offsets) cheaply. It does not hash their values: a
changed weight value is caught by the logits check itself.

## 6. Step digests and the chain

- digest *i* = SHA-256 of row *i*'s `V` values as binary32, little-endian, in vocabulary order (4·V bytes);
- `logits.steps[i]` = the first 16 hex characters of digest *i*;
- `logits.chain` = SHA-256 of the 21 bytes `vahana-logits-chain/1` followed by every digest's 32 raw bytes in step
  order.

The steps locate the first wrong step; the chain covers every bit of every row.

## 7. Choosing tokens

**Greedy** (`"sampler": "greedy"`): the index of the largest logit; ties go to the lowest index.

**`vahana-exact-sampler/1`**: every operation below is one IEEE-754 binary64 operation, round to nearest even, in
exactly this order, with no fused multiply-add. For step *i*:

1. **Uniform.** `u = (first 8 bytes of SHA-256("vahana-exact-sampler/1|{seed}|{i}|0"), as a little-endian unsigned
   64-bit integer, shifted right by 11) / 2^53`. The string is UTF-8 with `seed` and `i` in plain decimal; the final
   `0` is the batch row and is always `0` in a receipt.
2. **Scale.** `x[j] = float64(logit[j]) / temperature` for every token `j`.
3. **Exponentials.** `m = max(x)`; for every `j`, `p[j] = texp(x[j] - m)`, where `texp(z)` for `z ≤ 0` is:
   - if `z < -745`: `0`;
   - otherwise `k = roundHalfEven(z × 1.44269504088896338700)`,
     `r = (z − k × 6.93147180369123816490e-01) − k × 1.90821492927058770002e-10`,
     `q = 1 / 6227020800`, then for `n` = 12, 11, …, 0: `q = q × r + (1 / n!)` (with `1 / n!` computed as the
     binary64 division `1.0 / n!`, and `0! = 1`), and the result is `q × 2^k` (exact scaling, ldexp).
4. **Order.** Sort token ids by `p` descending; equal `p` keeps ascending token id (a stable sort). Call the sorted
   values `s[0..V-1]` and the ids `order[0..V-1]`.
5. **Cumulative sums.** `c[0] = s[0]`, `c[j] = c[j-1] + s[j]`, strictly left to right.
6. **Nucleus.** If `top_p < 1`: `n` = the number of `j` in `0..V-1` with `(c[j] − s[j]) < top_p × c[V-1]` (counted over
   all `j`, each comparison on its own computed values), then `n = max(n, 1)`. If `top_p = 1`: `n = V`.
7. **Pick.** `t = u × c[n-1]`; `idx` = the number of `j` in `0..n-1` with `c[j] ≤ t` (a right bisection); the token
   is `order[min(idx, n-1)]`.

A conforming sampler picks the same token as Vahana's on every input; the test vectors and the checker's own test
compare 10,000 draws.

## 8. Stopping

Let `E` be the set from `eos_token_id`, `N = max_new_tokens` and `out = output_ids`.

- In every case: `1 ≤ len(out) ≤ N`, and no token before the last is in `E`.
- No `stop`, or `stop` is `"eos"` or `"length"`: the last token is in `E`, or `len(out) = N`.
- `stop` is `"client"`: the caller ended generation early, for example on a stop string; the last token is not in
  `E`. Every token present is still checked; only the stopping point was the caller's choice.

## 9. Checking a receipt

A checker reports each check separately. The receipt passes only if every check it ran passed.

| Check | Needs | Passes when |
|---|---|---|
| `format` | the receipt | `format` is `vahana-receipt/1` and the fields have the types above |
| `intact` | the receipt | `receipt_id` matches section 4 |
| `stops` | the receipt | section 8 holds |
| `weights` | the model files | the fingerprint recomputed (same `mode`) equals `model.fingerprint.sha256`; fails if the fingerprint is null |
| `model_type` | the model | the model's architecture is `model.type` |
| `logits` | the logits | every step's digest starts with `steps[i]` and the chain matches |
| `tokens` | the logits | every output token follows from its step's logits (section 7) |

The logits come from running the model on `prompt_ids + output_ids[:-1]`. With attention-only models one
teacher-forced pass gives every step at once. Models with recurrent or linear-attention layers compute that pass
differently from their step-by-step decode, so for them the checker replays the decode with the receipt's settings.
The first step where `logits` or `tokens` fails is the first wrong step.

**What a pass proves:** these weights, run on this prompt with these settings, produce exactly these logits and
tokens. **What it does not prove:** who ran it (receipts are not signed), or anything about the weights beyond their
fingerprint.
