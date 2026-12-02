# D3: `vahana pull`, a download that knows whether the model will run here

**Why.** Mixture-of-Experts checkpoints are tens to hundreds of GB. Today a user downloads one, then finds out
whether this machine can run it, how, and how fast. Repos also carry duplicate formats (`.bin`, `.pt`, `.gguf`,
`original/` folders) that Vahana never reads.

**What ships.** `vahana pull REPO [--dir DIR] [--dry-run]`:
1. Before downloading any weights, reads the repo's config and safetensors headers over HTTP and says whether Vahana
   supports the architecture and its quantization, how many bytes it is, and the plan `vahana doctor` would give on
   this machine (GPU / RAM / disk placement, rough speed).
2. Refuses when the disk lacks the space (unless `--force`), before downloading.
3. Downloads only what Vahana reads: the safetensors shards, config and tokenizer files.

## Bars (pre-registered, 2026-12-02, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | For 6 public MoE repos (OLMoE-1B-7B, Qwen3-30B-A3B, a w4a16 Qwen3-30B, Mixtral-8x7B, DeepSeek-V2-Lite, gpt-oss-20b), `--dry-run` reports bytes equal to the repo's safetensors sizes, expert / non-expert bytes, a support verdict that matches Vahana's family list and quantization support, and a plan for this laptop, downloading no weights (only config.json) | run below |
| B2 | The download plan excludes every file Vahana does not read (other weight formats, `original/` and other subfolders) and includes every shard, the config and the tokenizer files | tests/test_pull.py (offline) + run below |
| B3 | With too little disk space it exits 2 before downloading; `--force` overrides | tests/test_pull.py |
| B4 | A small public MoE checkpoint pulled with `vahana pull` runs with `vahana run`, and the pulled directory contains only the planned files | run below |

## Results (2026-12-02, laptop: Windows, RTX 3050 Ti 4 GB, 16 GB RAM; dry_runs.json, dry_runs.txt, pull_and_run.txt)

| # | Result |
|---|---|
| B1 | **Met.** OLMoE-1B-7B (12.9 GB), Qwen3-30B-A3B (56.9 GB), RedHatAI Qwen3-30B-A3B w4a16 (15.6 GB, "exact 4-bit"), a Mixtral-8x7B fine-tune (87.0 GB), DeepSeek-V2-Lite (29.3 GB) and gpt-oss-20b, each checked from config.json and the safetensors headers alone. The download size equals the Hub's file sizes; expert + non-expert bytes equal the tensors' data (the files minus their JSON headers). gpt-oss-20b is reported as not supported (MXFP4) and exits 2 without downloading. Each gets a plan for this laptop (placement, cache share, rough speed) |
| B2 | **Met.** Offline tests cover the selection (shards named by the index, config and tokenizer files; no .bin, .pt, .gguf, README, licence or subfolders; a stale shard not in the index is left out). On the Hub, gpt-oss-20b's plan skips 25.6 GB of `metal/` and `original/` copies, and DeepSeek-V2-Lite's skips its custom-code files (transformers runs it natively) |
| B3 | **Met.** Too little disk: exit 2, nothing downloaded; `--force` downloads; `--dry-run` and unsupported models download nothing (tests/test_pull.py) |
| B4 | **Met, after two fixes.** Three tiny public MoE checkpoints (Mixtral, OLMoE, Qwen3-MoE from hf-internal-testing) pulled with `vahana pull`; each directory holds exactly the planned files, and each runs with `vahana run` |

**Found on the way (fixed):**
- Checkpoints stored in transformers 5's fused layout (`experts.gate_up_proj` [E, 2I, H], `experts.down_proj`
  [E, H, I], one file, no index) did not load: the loader looked for per-expert tensors whenever transformers listed a
  conversion for the architecture. It now uses per-expert names only when the file has them. Transformers 5.0-dev
  files also named the Qwen3-MoE router `mlp.router`; that name is accepted. tests/test_load_fused.py: the fused file
  gives the same logits, bit for bit, as the original.
- `vahana run` crashed with `UnicodeEncodeError` when the answer held a character the Windows console code page
  cannot show (any emoji or CJK text would do it). Output now replaces such characters instead.
