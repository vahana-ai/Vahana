# Changelog

Each version's evidence is in `experiments/` (pre-registered bars, run logs, raw results). Missed bars are recorded there too.

## Unreleased
- **The same results on a laptop and an H100.** With 1.5.0 from PyPI on a server with an NVIDIA H100 NVL: logprobs and top-5 lists for six model families are identical to the laptop's CPU and RTX 3050 Ti ([experiments/d8_logprobs](https://github.com/vahana-ai/Vahana/blob/main/experiments/d8_logprobs/README.md)), and an lm-eval run (arc_easy 200 questions, gsm8k 30) gives the same per-question results on the laptop's CPU, its GPU, its GPU with 4 concurrent requests, and the H100 ([experiments/d6_eval](https://github.com/vahana-ai/Vahana/blob/main/experiments/d6_eval/README.md)).
- **Demo: lockstep LLM NPCs.** `examples/lockstep_npc.py`: a laptop GPU and an H100 run the same sampled NPC dialogue in lockstep, turn by turn, with matching hashes; a desynced player is caught at the first differing turn ([experiments/i4_lockstep](https://github.com/vahana-ai/Vahana/blob/main/experiments/i4_lockstep/README.md), docs/lockstep.gif).

## 1.5.0 (2026-12-02)
- **The receipt format is a spec (D4).** [docs/receipt-spec.md](https://github.com/vahana-ai/Vahana/blob/main/docs/receipt-spec.md) defines `vahana-receipt/1` completely: fields, canonical JSON for the id, digests and chain, the exact sampler step by step, stopping rules and the checks. It ships with a JSON Schema, 28 frozen test vectors (valid, and damaged with the verdict each must get) and `vahana check`, a checker in one file using only the Python standard library: it reproduces Vahana's receipt ids and sampler bit for bit (10,000 of 10,000 draws), and with an engine's logits it checks digests and tokens too. `vahana verify` reports a malformed receipt instead of crashing. ([experiments/d4_receipt_spec](https://github.com/vahana-ai/Vahana/blob/main/experiments/d4_receipt_spec/README.md))
- **Exact logprobs for RL and evaluation (D8).** `vahana serve` returns OpenAI-compatible `logprobs` / `top_logprobs` (completions and chat, streaming included), `logprobs_mode` (`raw_logprobs` or `processed_logprobs`), accepts prompts as token ids and returns token ids (`return_token_ids`), and scores text with `echo` (`max_tokens: 0` scores without generating). Logprobs are computed in binary64 with IEEE basic operations only, so they are the same numbers on every CPU and GPU (the laptop CPU and RTX 3050 Ti agree on all six canary families). Scoring a finished rollout with `vahana_completion_start` returns exactly the generation-time logprobs, also on models with linear-attention layers, where a plain prefill gives different bits. `vahana.logprobs.score()` does the same from Python. Asking for top-5 logprobs costs 4.5% of serving speed (OLMoE on a laptop GPU). ([docs/logprobs.md](https://github.com/vahana-ai/Vahana/blob/main/docs/logprobs.md), [experiments/d8_logprobs](https://github.com/vahana-ai/Vahana/blob/main/experiments/d8_logprobs/README.md))
- **lm-evaluation-harness works against `vahana serve`** unchanged (`local-completions`): the server accepts a list of prompts per request, and lm-eval's scoring call (echo + logprobs + 1 token) is answered in one prefill, with the same bits as generating and then scoring (tested). Results comparing CPU and GPU evaluations are pending ([experiments/d6_eval](https://github.com/vahana-ai/Vahana/blob/main/experiments/d6_eval/README.md)).
- **Prefix cache in the server (D2).** `vahana serve --prefix-cache [DIR]`: requests that start like earlier ones (system prompts, tool lists, chat history) reuse the stored attention state and prefill only the new part, with the same bits as without the cache, solo or batched. Lookups happen in the request's own thread and stores in a background thread, so neither stalls other requests' decoding (p95 token gap 1.07× while storing). Laptop, Qwen3-30B 4-bit, a repeated 2,048-token prefix + 40 new tokens: first token in about 4 s instead of about 19 s (the 2 s goal is missed there: even 40 new tokens read most experts, which do not fit in 16 GB of RAM). Attention-only models. `VAHANA_TIMING=1` prints where a request's time goes. ([experiments/d2_serve_prefix](https://github.com/vahana-ai/Vahana/blob/main/experiments/d2_serve_prefix/README.md))
- **Snapshot tests that never flake (pytest plugin).** Installing Vahana adds a `vahana_snapshot` fixture: a test records the model's exact answer once (a receipt in `__vahana_snapshots__/`), and every later run checks it bit for bit in one teacher-forced pass, on any CPU or GPU, failing at the first differing step and token when the weights, prompt, settings or model code changed. Recorded on the laptop GPU, checked on its CPU, and the reverse (OLMoE). `--vahana-update` re-records; on CI a missing snapshot fails. ([experiments/i5_snapshot_tests](https://github.com/vahana-ai/Vahana/blob/main/experiments/i5_snapshot_tests/README.md))
- **`vahana pull REPO` (D3).** Checks a Hub model before downloading it: from config.json and the safetensors headers alone, it says whether Vahana supports the architecture and quantization, how big it is, and how it would run on this machine; refuses when the disk is too small; then downloads only what Vahana reads (no .bin / .pt / .gguf copies or `original/` folders: 25.6 GB skipped for gpt-oss-20b). ([experiments/d3_pull](https://github.com/vahana-ai/Vahana/blob/main/experiments/d3_pull/README.md))
- **Checkpoints saved by transformers 5 load** (fused `experts.gate_up_proj` / `down_proj` tensors), with the same bits as the per-expert original.
- **Windows: `vahana run` no longer crashes** printing a character the console cannot show (emoji, CJK).
- **Server:** a 500 now leaves its traceback in the server's log.
- **Single-file checkpoints load.** `model.safetensors` without an index file (most small models) used to fail to load.
- **`vahana serve` fits small GPUs.** The default 16 slots × 4,096 tokens needed more KV cache than a 4 GB GPU has; the first request ran out of memory and every later one failed. The engine now sizes its slots to the free GPU memory at startup (and says so), and allocates its cache all or nothing.
- **Fix: two models in one process.** The CPU expert kernel keeps one table per layer slot, and preparing a second model overwrote the first model's slots, so the first model silently computed with the second model's experts. A model now re-registers its experts whenever another one has taken its slots. Single-model use was never affected; `vahana canary --every --receipt` was (it would have failed healthy machines from its second pass).

## 1.4.2 (2026-12-02)
- **Canary:** `--bit` outside the value's width (e.g. 16 for bf16) and injection into a non-contiguous output now raise instead of silently flipping nothing (which read as a masked fault); unknown `--families` names are an argument error.
- **Server:** the one-request-at-a-time path sends inputs to the model's own device when it was not loaded by Vahana.
- **Batching guard:** per-row cache state held in a dict under an unknown name now raises, as tensors already did.
- **Receipts:** an answer cut short by a stop string (`"stop": "client"`, from 1.4.1 servers) needs `vahana verify` 1.4.1 or newer; 1.4.0 reports its `stops` check as failed.

## 1.4.1 (2026-12-02)
- **Receipts from the server (D1).** `vahana serve` returns a verifiable receipt when a request adds `"receipt": true` (both `/v1/completions` and `/v1/chat/completions`; in the last chunk when streaming). Receipts from a continuous batch are identical to the same request run alone, and `vahana verify` checks them on any machine. Requests without it record nothing. Receipts now record why generation stopped (`eos`, `length`, or `client` for a stop string), so an answer cut short by a stop string still verifies. ([experiments/d1_serve_receipts](https://github.com/vahana-ai/Vahana/blob/main/experiments/d1_serve_receipts/README.md))
- **`vahana canary` (D7): a hardware check across vendors.** Every CPU and GPU on the machine runs a small battery (6 tiny MoE families covering dense, MLA, linear and sink attention, plus the exact sampler) that must reproduce one shared reference; with several devices they must also agree with each other. PASS/FAIL per device and check, a JSON report, exit code 1 on failure, `--every N` to repeat, and `--receipt` to also verify real receipts. `--inject expert|attention|logits --bit N` flips one bit to demonstrate detection: in a sweep, every flip that changed the output was caught (108/108 from bit 4 up); flips in the lowest mantissa bits of intermediate values were sometimes absorbed by rounding and left the output bit-identical (6 of 144). The laptop's CPU and RTX 3050 Ti agree on every hash. ([experiments/d7_canary](https://github.com/vahana-ai/Vahana/blob/main/experiments/d7_canary/README.md))
- **Server fix:** the first batch of concurrent requests after startup on a GPU failed with `cudaErrorStreamCaptureInvalidated` (a request thread copied prompt ids to the GPU while the engine captured its CUDA graph). Prompt ids now stay on the CPU in request threads.
- **Fix: continuous batching of Qwen3.5 (linear attention) under transformers 5.12–5.20.** Those releases keep each linear-attention layer's conv and recurrent state in a dict, which the hybrid batcher did not merge, so a second concurrent request failed with a tensor size mismatch. Both layouts are now merged and trimmed; a receipt test with 8 concurrent requests covers it on every CI platform.
- **Server fixes:** an error during a streamed request is sent as an error event inside the stream, then `[DONE]` (it used to write a second HTTP response into the open stream); `"receipt": "false"` and `"stream": "false"` sent as strings now mean false; `vahana verify --model` on a receipt that names no weights reports the weights check as failed instead of crashing.
- **Canary:** the sampler check runs once per pass on the host (it is pure fp64 on the CPU) and is reported as `sampler` at the top of the JSON report; `--receipt` with `--every` loads each model once instead of on every pass.
- README: the demo GIF uses an absolute URL (relative links break on PyPI; CI's link test caught it).

## 1.4.0 (2026-11-29)
- **Faster decode on small GPUs, same bits.**
  - On GPUs under 12 GB:
    - 4-bit attention weights stay 4-bit on the GPU (a kernel rebuilds 1.3's exact bf16 weight);
    - the embedding table moves to CPU RAM;
    - the expert-cache reserve is capped at 25% of the GPU.
  - The 4-bit CPU kernel decodes nibbles more cheaply and uses 64-row tasks.
  - Laptop RTX 3050 Ti, Qwen3-30B 4-bit: typical decode step 76.6 → 58–63 ms (14.8–16.5 tok/s on a quiet machine).
  - Against llama.cpp on the same laptop, in an alternating warm protocol: **1.41× faster decode** (median 16.44 vs 11.64 tok/s, 10 runs each, ranges not overlapping). About 2× faster under memory pressure.
- **GPU expert kernels skip uncached slots** (GPU expert time 19.6 → 7.6 ms per token on the laptop). A **fused combine kernel** keeps the summation order. **H100: 55.9 → 70.8 tok/s.** Same bits.
- **Graph and cache reuse across `generate` calls:** about 0.2–0.7 s saved per call.
- **Adaptive GPU expert cache:** what the cache holds now follows the text. It re-picks each layer's experts from the prompt's routing and swaps a few per decode step; a fixed cache served only 8–19% of real decode uses. Same bits whatever it holds (tests swap after every step). `VAHANA_ADAPTIVE_CACHE=0` keeps it fixed.
- **4-bit attention decode kernel** unrolled, with launch shapes per matrix: 132 → 80 µs per layer on a laptop GPU. Same bits.
- **Laptop, Qwen3-30B 4-bit, against llama.cpp on the same machine:** decode **1.86×** on the benchmark text (21.4 vs 11.6 tok/s). On five real prompts, decode **1.57×** (15.3 vs 9.7 tok/s) and time to first token **2.8× faster** (2.9 vs 8.2 s).
- **When the experts do not fit in RAM** (Qwen3-30B's 14.3 GB of 4-bit experts on a 16 GB laptop):
  - **Cold-expert prefetch** is on by default when the CPU experts exceed 80% of RAM. An expert that a layer has not used lately has probably been paged out, so it is requested from the OS in one large read instead of thousands of small page faults. Real-prompt decode 14.0 → 15.3 tok/s, and a faster first token.
  - **Pages Vahana no longer reads are released first:** the checkpoint's non-expert tensors after a GPU load, and the RAM copies of GPU-cached experts.
  - Both are hints to the OS, so the bits are the same.
- **On a second machine, a free Google Colab T4** (15 GB GPU, 12.7 GB RAM, 1 CPU core), against llama.cpp at its own best setting: decode **1.96×** on the benchmark text (17.05 vs 8.70 tok/s), **1.65×** on real prompts (8.85 vs 5.37), first token **3.4× sooner** (3.7 vs 12.8 s). The selftest gives the reference bits on the T4.
- **Faster CPU-only decode, same bits.** Laptop with its GPU hidden, 4 threads, Qwen3-30B 4-bit: 2.05 → 2.94 tok/s (1.43×, alternating A/B).
  - 4-bit attention linears stay 4-bit on the CPU too: the kernel rebuilds 1.3's weight bf16(q·s) before the same fma sequence (1.24× alone; a quarter of the bytes).
  - RMSNorm runs as one C++ call with the TwinMode arithmetic step for step, used only where checked bit-equal per norm class (+13%).
  - CPU-only thread default: one per physical core, or every CPU under 4 cores (was every CPU but 2, a GPU-machine rule). Laptop, 8 cores / 16 CPUs: 2.40 → 2.75 tok/s.
  - Kernel calls skip TwinMode's Python dispatch for the tensor metadata they read (about 13,000 dispatches per token; +5.7%). Only exact operations (allocation, copies, widening) run outside it.
- **Mixtral-8x7B, a second model family, on a T4** (Modal, plenty of RAM): decode about level with llama.cpp (benchmark text 8.55 vs 8.28 tok/s; real prompts 5.32 vs 4.29, with llama.cpp moved from its tuned setting to one that completes), first token **2.0× sooner** (2.5 vs 5.0 s).
- **On a 16 GB Apple M4,** Vahana (CPU, NEON, exact) against llama.cpp with Metal at its best setting: decode **1.98×** on the benchmark text (5.54 vs 2.80 tok/s), **5.4×** on real prompts (4.63 vs 0.86), first token **1.9× sooner** (5.9 vs 11.2 s). The selftest gives the reference bits on the M4.
- **With no GPU, llama.cpp is faster.** On a 2-core Kaggle CPU, both engines tuned: decode 1.35 vs 6.35 tok/s on the benchmark text and 1.34 vs 5.43 on real prompts, first token 13.9 vs 11.6 s. After the CPU work above, a second run (another 2-core session): 2.21 vs 7.91 and 2.00 vs 6.88 tok/s, first token 10.3 vs 8.8 s (decode 0.21× → 0.28× of llama.cpp). The CPU selftest still gives the reference bits there.
- **Quality against the bf16 original** (WikiText-2, 8,160 tokens, llama.cpp's statistics): mean KL divergence **0.065**, against **0.093** for llama.cpp's Q4_K_M. The top token matches the original's 90.6% of the time, against 88.9%. llama.cpp's own implementation accounts for only 0.003 of its divergence. See `experiments/v15_quality`.
- **4-bit checkpoints with fp16 group scales now load** (many GPTQ / compressed-tensors exports, e.g. nm-testing's Mixtral-8x7B W4A16). They failed with "twin-q4 needs bf16 scales". A weight is q × s with an fp16 scale: at most 4 + 11 significant bits, exact in fp32, and its product with a bf16 activation still fits fp32's 24 bits, so the same twin arithmetic applies and every device gives the same bits. The records keep their layout; dtype int8 marks fp16 scales (CPU kernels on every ISA, the GPU expert cache, prefill and 4-bit linears).
- **Fix: caches could cross between look-alike checkpoints.** The converted 4-bit experts (`~/.cache/vahana/q4`) were keyed on `model.safetensors.index.json` alone, and the prefix cache on a fingerprint of the safetensors headers. A fine-tune quantized like its base model has both identical, so it could run the base model's experts or reuse its cached prompts. Both keys now also cover the checkpoint's location and its files' sizes and times (the receipt fingerprint is unchanged). A test loads a real-format 4-bit checkpoint (Mixtral and Qwen3-MoE) end to end and checks that the CPU and GPU give the same bits.
- **Fix: Vahana starts in containers that forbid `set_mempolicy`** (Docker's default seccomp profile, Kaggle). Switching off NUMA balancing is a speed hint, so a refusal is now logged instead of stopping the run. It also uses the right syscall number on ARM64 Linux.
- **One-command reproduction:** `experiments/reproduce/vs_llamacpp.py` downloads everything after asking and tunes llama.cpp (and, CPU-only, Vahana's thread count). It runs both engines and, with `--quality`, the quality comparison, then prints the table.
- **The first decode step of a call no longer runs eagerly** once the model is warm: it captures the CUDA graph straight away (430–840 → 56–92 ms on Windows). Same bits.
  - H100: unchanged.
  - Details: [experiments/v15_decode](https://github.com/vahana-ai/Vahana/blob/main/experiments/v15_decode/README.md).

## 1.3.2 (2026-11-27)
- The PyPI page's links work. The README, which is also the PyPI description, used relative links, and those break on PyPI; they are now absolute GitHub URLs. A test keeps them that way.

## 1.3.1 (2026-11-27)
- A GPU run without a working Triton now fails at once, with the import error and the fix. Before, every GPU path crashed with a cryptic `TypeError` from a stand-in kernel. `vahana selftest` and `vahana doctor` show the reason too.
- `vahana[gpu]` installs `setuptools` on Linux. Triton 3.2+ imports it at startup, and a fresh Python 3.12 venv lacks it.
- `vahana --help` lists `verify` and `bench`. The README has a first-five-minutes guide.
- Validated on a third GPU: NVIDIA A100 80GB. The GPU selftest is 18/18, and the prefill, prefix-cache and receipt tests pass, with 1.3.0 installed from PyPI.

## 1.3.0 (2026-11-26)
This release brings together the 1.1–1.3 work:
- transformers 5.12–5.24;
- exact 4-bit;
- receipts and bench;
- fast exact prefill and the prefix cache.

It also adds a same-laptop comparison with llama.cpp ([experiments/v14_llamacpp](experiments/v14_llamacpp/README.md)).

Behavior changes:
- **Seeded sampling.** Seeded outputs differ from 1.0, because sampling now uses the exact sampler. The same seed now gives the same tokens on every machine.
- **Long prompts on a GPU** take the new prefill path. It gives the same bits; `VAHANA_PREFILL_GPU=0` turns it off.

- **Persistent prefix cache** (`vahana run --prefix-cache [DIR]`, `generate(prefix_cache=...)`).
  - A prompt that starts like an earlier one (a document, a system prompt) reuses that prefix's attention state from disk and prefills only the rest.
  - The logits are bit-identical to a full prefill.
  - Laptop, Qwen3-30B 4-bit, 2,048-token document with a new question: 12.2 → 1.5 s to first token.
  - Batch 1, attention models.
- **Long prompts are much faster on small GPUs, with the same bits.**
  - From 32 tokens, a prefill streams each layer's CPU-resident experts to the GPU and runs them with new tiled kernels.
  - The kernels keep the CPU kernel's exact arithmetic. Only the tiling changes, so the logits are bit-identical (also across machines).
  - Qwen3-30B 4-bit on the 4 GB laptop: 512-token prompt 24.8 → 5.7 s, 2,048-token prompt 82 → 9.6 s.
  - H100 with a 4 GB expert cache: 2,048 tokens 16.0 → 3.8 s.
  - Twin linears also have a tiled prefill kernel (1.4–2× on projections).
  - `VAHANA_PREFILL_GPU=0` turns the path off.
  - Details: [experiments/v13_prefill](experiments/v13_prefill/README.md).
- **Receipts: verifiable inference** (`vahana run --receipt`, `vahana verify`).
  - A receipt records the prompt, settings, weight fingerprint, output and a digest of every step's logits. Anyone with the same weights can check it bit for bit on their own hardware.
  - Attention models are checked with one teacher-forced pass: prefill logits equal decode logits bit for bit in every tested family.
  - Hybrid models (Qwen3.5) are replayed.
  - Laptop RTX 3050 Ti (Windows) receipts verify on an H100 GPU and on an AVX-512 CPU (Linux): OLMoE greedy and sampled, Qwen3-30B 4-bit sampled. Qwen3.5-35B hybrid receipts made on the H100 GPU also verify on its CPU (replay).
  - Details: [experiments/v12_receipts](experiments/v12_receipts/README.md).
- **Exact sampling.** `temperature`/`top_p`/`seed` now use Vahana's exact sampler: IEEE basic operations only, and a SHA-256 counter stream instead of torch's generator. The same seed gives the same tokens on every machine and every numpy/torch version. This applies in the server and in `vahana run`; seeded outputs differ from 1.0's.
- **`vahana bench MODEL`**: one command reports:
  - load time, time to first token and prefill tok/s;
  - decode tok/s with p50/p95 per-token latency;
  - peak GPU memory and RAM;
  - a receipt verified on the spot, and two selftest families;
  - `--json` for publishing.
- **transformers 5.12–5.24 supported** (was 5.12–5.13).
  - Some releases change a model family's code (Qwen3.5-MoE at 5.14 and 5.17, gpt-oss at 5.19), which changes that family's outputs on every machine alike.
  - The selftest now keeps a reference per transformers version and only warns outside the validated range.
  - CI checks all 13 supported releases, plus a canary on the newest one.
  - Fix: transformers 5.17+ runs Qwen3.5 through a LAPACK triangular solve whose rounding varied by CPU (x86 vs ARM runners gave different bits). Vahana now computes it exactly (`tmath.tsolve_triangular`).
  - `vahana selftest` now audits every family and fails any that uses a float op outside Vahana's exact math, even when the local hash matches.
  - Details: [experiments/v11_transformers](experiments/v11_transformers/README.md).
- **Exact 4-bit experts (twin-q4).** Vahana runs 4-bit MoE checkpoints (compressed-tensors pack-quantized int4, e.g. GPTQ w4a16) with identical bits on every CPU instruction set and machine.
  - Qwen3-30B-A3B w4a16 on a 4 GB laptop GPU with 15 GB RAM: 0.96 → 4.66 tok/s, disk traffic per token 1.8 → 0.09 GB.
  - Identical output hashes on an Intel laptop (Windows, AVX2) and an AMD EPYC server (Linux, AVX-512).
  - Quality is the checkpoint's own.
  - Details: [experiments/v12_q4](experiments/v12_q4/README.md).
- **GPU-cached and CPU experts now run at the same time.** Previously the GPU's cached experts ran first and the CPU part ran after.
  - Qwen3-30B on an H100 with a 16 GB expert cache: median decode 13.2 → 18.0 tok/s, on a shared and noisy machine; about 1.16× at matched load.
  - Same bits. `VAHANA_OVERLAP=0` restores the old path.
  - No gain when the cache holds little, for example a 4 GB laptop GPU.
  - Details: [experiments/v11_overlap](experiments/v11_overlap/README.md).

## 1.0.1 (2026-11-25)
- The macOS wheel is tagged `macosx_11_0_arm64` instead of `universal2`. It only ever contained Apple-silicon kernels, so on an Intel Mac pip would install 1.0.0 and its kernel would fail to load. Intel Macs can build from the source distribution.

## 1.0.0 (2026-11-24)
First public release (beta). The exactness guarantee is stable. Licensed under Apache-2.0.
- Dependencies pinned to the validated range: transformers 5.12–5.13 (later releases change Qwen3.5-MoE and gpt-oss outputs; found by a clean-install test before publishing), torch ≥ 2.4. CI logs the versions it tested, and a `compat` job runs the selftest on every transformers release.
- Docs: README quick start, [docs/benchmarks.md](docs/benchmarks.md) (every number linked to its experiment), this changelog.
- `vahana --version`. `vahana --help` lists `selftest` and `doctor`.
- Release pipeline: a version tag builds and checks every platform's wheel plus an sdist, then publishes to PyPI by trusted publishing ([docs/RELEASING.md](docs/RELEASING.md)). `pip install "vahana[gpu]"` picks Triton on Linux and triton-windows on Windows.
- No engine changes since 0.5.

## 0.5 (streaming and doctor)
- **Expert prefetch for disk streaming** (`VAHANA_PREFETCH=1/2`, opt-in): `PrefetchVirtualMemory` / `madvise(WILLNEED)` hints.
  - Mode 2 predicts the next layer's experts with its router (98% recall).
  - Hints only, so the bits are identical. On a saturated laptop NVMe it gives 1.15×.
- `vahana doctor MODEL --measure`: loads as `vahana run` would and times a real decode.
- `vahana run` / `serve`: `--gpu-cache` (default `auto`) caches the hottest experts in spare GPU memory.

## 0.4 (serving)
- **0.4-c:** exact batching and serving for linear-attention hybrids (Qwen3.5-MoE, MiniMax). Each request is prefilled alone and decode steps are shared. Real Qwen3.5-35B-A3B: 8/8 bit-identical, 4.35× one at a time.
  - Loader: vision-language checkpoints (text model under `model.language_model.`) and fused 3-D expert tensors.
  - Fix: `decode.generate` now stops at EOS for dynamic-cache models.
- **0.4-b:** `engine.Engine`, continuous batching behind the OpenAI-compatible server (`vahana serve --slots`). Requests join and leave between steps, and every response is bit-identical to running it alone. 7.4× one at a time.
- **0.4-a:** CPU expert jobs take up to 64 rows and skip padding: Qwen3-30B at batch 64 is 2.46× faster.

## 0.3 (speed at the same bits)
- **0.3-e:** `vahana.generate_batch`: batched decoding where each request keeps its solo bits.
- **0.3-d:** multi-token twin linear (one weight load for up to 8 tokens).
- **0.3-c:** fused router softmax and grouped GPU expert kernels.
  - Fixes an FTZ issue: Triton 3.0 flushed subnormals in library division. Vahana now emits PTX `div.rn` / `sqrt.rn` directly.
  - The softmax uses one canonical NaN on every device.
- **0.3-b:** exact speculative decoding (prompt lookup), bit-identical to plain greedy.
- **0.3-a:** a GPU↔CPU mailbox replaces CUDA host callbacks (1.72× on Qwen3-30B), and a GPU expert cache for the most-used experts.

## 0.2 (portability)
- One CPU kernel for AVX-512, AVX2, NEON and scalar, behind a plain C ABI: no libtorch or OpenMP dependency; wheels for Linux x86-64 / arm64, Windows, macOS.
- Twin arithmetic for every operation, so CPU-only machines give the same bits as a GPU.
- `vahana selftest`, `vahana doctor`; models bigger than RAM are streamed from disk, still exact.

## 0.1
- MoE experts in CPU RAM on an exact CPU kernel, everything else on one GPU, CUDA-graph decode, and an OpenAI-compatible server.
- Batch-invariant attention. NX12 lossless expert encoding.
- Validated on DeepSeek-V2 236B, Mixtral-8x7B, Qwen-MoE and OLMoE.
