# D7: `vahana canary`, a hardware check that works on any vendor's chips

**Why.** Silent data corruption (a chip that computes a wrong value and reports nothing) is a known fleet-scale problem
in AI infrastructure, and today's screening tools are each vendor's own (NVIDIA DCGM, AMD's field health check, Intel
OpenDCDiag). Vahana's arithmetic gives one golden answer for every CPU and GPU, so a mismatch anywhere means a faulty
device, a wrong driver or library, or a host that isn't running what it claims. Canary turns that into a command.

**What it runs** (`vahana canary`, default: every device on the machine; models and receipts per device):
- **models:** tiny MoE models from the selftest families (numpy-seeded weights, the same bits everywhere) covering
  dense attention, MLA (DeepSeek-V3), linear attention (Qwen3.5) and sink attention (gpt-oss); each must reproduce its
  reference hash for the installed transformers version.
- **sampler (once per pass, on the host):** the exact sampler over fixed logits must reproduce a fixed token stream
  (pure fp64 arithmetic on the CPU, so it is the same check for every device).
- **receipts (optional):** real receipts passed with `--receipt FILE --model DIR` must verify on each device.
- **agreement:** with more than one device, every device must give the same hashes as the others, which needs no
  reference and still catches a fault.

It prints PASS/FAIL per device and per check, writes a JSON report (`--json`), exits 1 on any FAIL, and can repeat on a
schedule (`--every MINUTES`).

**Proving it catches faults.** `--inject expert|attention|logits` flips the lowest mantissa bit of one bf16 value in
one expert's output, one attention output, or the final logits, once per model run: the smallest possible numeric
corruption. It exists only to show detection; injected faults are not real hardware faults.

## Bars (pre-registered, 2026-12-01, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | A clean run passes every check on this laptop's CPU (and on CI's Linux x86/ARM, macOS and Windows runners through the test) | `vahana canary --device cpu`; tests/test_canary.py |
| B2 | Every injected single-bit flip is caught: 3 sites (expert, attention, logits) × every family in the default battery, 100% detection, and the report names the failing family | tests/test_canary.py |
| B3 | The default battery takes ≤ 60 s on the laptop CPU | timed run below |
| B4 | The JSON report lists host, devices, each check's result and the verdict; exit code 1 on any FAIL | test + run below |
| B5 | With a GPU present, CPU and GPU agree on every hash | pending a CUDA torch env on the laptop |

## Results (2026-12-01/02, laptop: Windows, AVX2 CPU, RTX 3050 Ti 4 GB)

| # | Result |
|---|---|
| B1 | **Met.** Clean run on the CPU: 6/6 families and the sampler PASS (torch 2.10 CPU, transformers 5.22). With the CUDA env (torch 2.11+cu128, transformers 5.20.2) the CPU and the GPU both PASS. tests/test_canary.py: 19 passed |
| B2 | **Missed as written (13/18), explained by the sweep below.** The pre-registered bar flipped the *lowest* mantissa bit and asked for 100% detection: final logits 6/6, attention outputs 5/6, expert outputs 2/6. Every miss is a *masked* flip: the changed value is so small next to the residual it is added to that bf16 rounding absorbs it, and the model's output is bit-identical to the clean run. No output-based check can see a masked flip, and it changes nothing anyone receives. Every flip that changed the output was caught, and the report names the family |
| B3 | **Met.** Default battery: 22.7 s on the laptop CPU (bar ≤ 60 s); CPU + GPU with the agreement check: 25.7 s |
| B4 | **Met.** The JSON report has host (name, platform, machine, torch, transformers, vahana), per-device checks with hashes and wanted hashes, the injection settings and the verdict; exit code 1 on any FAIL (tested) |
| B5 | **Met.** `vahana canary --device all`: the CPU and the RTX 3050 Ti give identical hashes for all 6 families and the sampler; agreement PASS (canary_laptop_cpu_gpu.json) |

**Detection sweep** (sweep.py → sweep_cpu.json; one flip per run, 3 sites × 6 families × 8 bit positions, 294 s on the
laptop CPU). bf16 bits 0–6 are mantissa, 7–14 exponent, 15 sign. Each cell: flips caught / runs.

| site | bit 0 | bit 2 | bit 4 | bit 6 | bit 7 | bit 10 | bit 14 | bit 15 |
|---|---|---|---|---|---|---|---|---|
| expert output | 2/6 | 5/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| attention output | 5/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |
| final logits | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 | 6/6 |

Overall 138/144. All 6 misses are in the two lowest mantissa bits (bits 0 and 2), at an expert or attention output,
and all are masked. From bit 4 up, **108/108** flips were caught at every site and in every family.

**What this supports saying:** Canary catches every injected single-bit fault that changes a model's output, on any of
the CPUs and GPUs Vahana runs on, with one shared reference; faults in the lowest mantissa bits of intermediate values
are often absorbed by rounding and are then harmless for that input. These are injected faults, not field data: a
claim about real silent data corruption needs a partner's fleet.
