# D4: the receipt format as a spec others can implement

**Why.** A receipt is only useful outside Vahana if another server, network or auditor can produce and check one
without reading Vahana's source. D4 writes the `vahana-receipt/1` format down as a spec
([docs/receipt-spec.md](../../docs/receipt-spec.md)), ships a JSON Schema, freezes test vectors in the repo, and
adds a standalone checker that uses only the Python standard library: no numpy, no torch, no Vahana.

**What a checker without the model can do.** Without the weights nobody can recompute the logits, but a checker can
confirm the receipt is well formed and untouched (its id), that its tokens stop where the rules say, and, given the
logits from any engine, that the logits match the digests and chain and that the tokens follow from them (greedy, or
the exact sampler, re-implemented from the spec). That last part is the contract another engine has to meet.

## Bars (pre-registered, 2026-12-02, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | The JSON Schema (draft 2020-12) accepts every receipt in the vector set and every receipt the receipt and server tests produce (greedy and sampled; eos, length and client stops; attention and hybrid models), and rejects each malformed vector (at least 8 kinds of damage) | tests/test_receipt_spec.py |
| B2 | The standalone checker (one file, standard library only, written from the spec) reproduces `receipt_id` for every vector and agrees with `vahana verify` on the format, intact and stops verdicts for every vector, valid and damaged: 100% | tests/test_receipt_spec.py |
| B3 | The checker's sampler, written from the spec in plain Python floats, picks the same token as Vahana's numpy sampler on 10,000 draws over random logits (vocab sizes 2 to 4,096, temperatures 0.05 to 5, top-p 0.01 to 1, ties included): 100% | tests/test_receipt_spec.py |
| B4 | Given a vector's logits (stored next to it), the checker recomputes the step digests, the chain and the tokens: every valid vector passes, and every vector with one edited token or one edited logit fails at that step | tests/test_receipt_spec.py |
| B5 | The frozen vectors from attention models verify with `vahana verify` on every CI platform (Linux x86/ARM, macOS, Windows), so a later version cannot silently stop accepting old receipts | CI Tests (CPU) |

Vectors from Qwen3.5 (linear attention) are checked at the logits level (B4) everywhere; re-running the model on them
is tied to the transformers versions whose model code gives the same bits (the selftest's per-version references), so
B5 covers the attention vectors, whose model reference is the same on every supported version.

## Results (2026-12-02, laptop: Windows, torch 2.10 CPU + transformers 5.13; CUDA env torch 2.11 + transformers 5.20)

| # | Result |
|---|---|
| B1 | **Missed as written (11 of 12 malformed kinds), by design of JSON Schema.** The schema accepts all 16 well-formed vectors and live receipts from 5 settings (greedy and sampled; eos, length and client stops; olmoe, deepseek_v3, Qwen3.5), and rejects 11 of the 12 malformed vectors. The miss is `d08_rows_mismatch`: `logits.rows` must equal the length of `output_ids`, a rule that compares two fields, which JSON Schema cannot express. The spec states the rule and the checker rejects it; the test records the exception explicitly |
| B2 | **Met.** The checker's own canonical-JSON writer reproduces `receipt_id` for every vector (and equals `json.dumps` on 3,000 fuzzed objects with non-ASCII, astral characters and floats from 1e-8 to 1e20). Its format, intact and stops verdicts match the manifest for all 28 vectors and match `vahana verify` on all 27 vectors it runs (every vector except the Qwen3.5 one, whose model bits depend on the transformers version). `vahana verify` now uses the same format rules, so a malformed receipt is reported instead of crashing |
| B3 | **Met.** 10,000 / 10,000 draws identical (vocab 2 to 4,096, T 0.05 to 5, top-p 0.01 to 1, ties); `texp` bit-identical at 4,001 points from -800 to 0 |
| B4 | **Met.** With each vector's logits file the checker passes all valid vectors and finds the exact step for an edited token (step 3), an edited step digest (step 2) and an edited logit value (step 4). An edited prompt is consistent with its recorded logits, so only re-running the model catches it (step 0); the manifest says so |
| B5 | Locally met on Windows (CPU) and in the CUDA env; CI's four platforms run the same test on the next push |

**A real bug found on the way (fixed).** Verifying the vectors failed whenever another model family had been prepared
earlier in the same process. The CPU expert kernel keeps one process-wide table per layer slot, and a second model's
`prepare` overwrote the first model's slots, so the first model silently computed with the second model's experts.
Every single-model use (run, serve, verify, selftest, canary's fresh-per-family checks) was unaffected, but a process
holding two models was not, and `vahana canary --every --receipt` (which keeps the receipt's model loaded since 1.4.1)
would have failed healthy machines from its second pass. Every slot registration now goes through one helper that
records it on the layer; a layer whose slot was taken replays its registrations before it runs (every `generate`,
every engine step, every eager expert call). tests/test_two_models.py interleaves three models and an engine. One
vector generated before the fix had wrong logits for that reason; all vectors were regenerated after it.

**What this supports saying:** `vahana-receipt/1` is written down completely enough that a 334-line file using only
the Python standard library reproduces Vahana's receipt ids and sampler bit for bit; any engine that produces the same
logits can issue and check these receipts.
