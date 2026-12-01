# Idea 5: snapshot tests for LLM apps that never flake

**Why.** Tests of LLM features are flaky: the same prompt gives different text on a developer's GPU, a CI runner and
next week's library versions, so teams either skip them or record and replay API responses, which says nothing about
the model. With Vahana the answer is a pure function of (weights, prompt, settings) on every CPU and GPU, so a test
can record what the model answered once and check it bit for bit forever, on a free CPU runner.

**What ships.** A pytest plugin (installed with Vahana, no configuration):

```python
def test_summary(vahana_snapshot):
    out = vahana_snapshot("Summarize: ...", model="models/OLMoE-1B-7B-0924", max_tokens=32)
    assert "printing press" in out.text          # ordinary assertions on the answer
```

The first run (or `pytest --vahana-update`) records a receipt in `__vahana_snapshots__/`. Every later run checks it
with one teacher-forced pass (no generation) and fails with the first differing step and token when anything changed:
the weights, the prompt, the settings, the model code.

## Bars (pre-registered, 2026-12-02, before any code)

| # | Bar | How it is checked |
|---|---|---|
| B1 | A snapshot recorded on the laptop GPU passes on the laptop CPU, and one recorded on the CPU passes on the GPU (OLMoE-1B-7B, greedy and sampled) | run below |
| B2 | A changed prompt, setting, weight file or model output fails, and the message names the first differing step and the two tokens; an unchanged run passes | tests/test_snapshot.py |
| B3 | The plugin's own tests pass on CI's four CPU platforms (Linux x86/ARM, macOS, Windows) with snapshots recorded on this laptop | CI Tests (CPU) |
| B4 | Checking a snapshot is cheaper than generating it: for a 64-token answer, ≤ 40% of the generation time (one prefill pass instead of 64 decode steps), OLMoE on the laptop CPU | run below |

## Results (2026-12-02, laptop: Windows, AVX2 CPU, RTX 3050 Ti 4 GB; real pytest runs, results.json)

| # | Result |
|---|---|
| B1 | **Met.** OLMoE-1B-7B, 64-token answers, greedy and sampled (T=0.8, top-p 0.9): snapshots recorded with `--vahana-device cuda` pass with `--vahana-device cpu`, and snapshots recorded on the CPU pass on the GPU |
| B2 | **Met.** A changed prompt and changed settings each fail with a message saying so; a changed answer fails naming the first differing step, the recorded token and the token the model gives now; a checkpoint with edited weights fails; an unchanged run passes; `--vahana-update` re-records; a missing snapshot fails on CI instead of being recorded (tests/test_snapshot.py, 7 tests) |
| B3 | Pending CI: `tests/__vahana_snapshots__/` holds a snapshot recorded on this laptop's CPU, which CI's four platforms must verify |
| B4 | **Missed narrowly (41%; bar ≤ 40%).** On the laptop CPU, checking the sampled 64-token answer took 7.79 s against 19.02 s to generate it (0.41). The greedy pair (19.37 s vs 32.00 s, 0.61) includes loading the model, which happens inside the first call, so it is not a fair pair. The check is one prefill pass instead of 64 decode steps, but 64 tokens of MoE prefill on the CPU still touch most experts, so it costs more than the step count suggests |

**Found on the way (fixed):** `vahana.loader.load` required `model.safetensors.index.json`, so single-file
checkpoints (most small models on the Hub ship one `model.safetensors` and no index) could not be loaded. It now scans
the file's header instead. And with no tokenizer files, transformers 5 still returns a tokenizer that encodes text to
nothing; the plugin detects that and falls back to a byte tokenizer.

**What this supports saying:** a test of an LLM feature can pin the model's exact answer, recorded on a GPU and
checked on a free CPU CI runner, and fails only when the answer really changed, at the step where it changed.
