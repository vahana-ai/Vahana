"""B1/B4 demo: real OLMoE-1B-7B snapshots. Run with --vahana-device cuda or cpu (see ../run.py)."""
import os
import time

import pytest

MODEL = os.environ.get("VAHANA_DEMO_MODEL", "")
pytestmark = pytest.mark.skipif(not MODEL, reason="set VAHANA_DEMO_MODEL to a model directory")


@pytest.mark.parametrize("temp", [0.0, 0.8])
def test_answer(vahana_snapshot, temp):
    t = time.perf_counter()
    out = vahana_snapshot("The printing press changed Europe because", model=MODEL, max_tokens=64,
                          temperature=temp, top_p=0.9, seed=7, name=f"t{temp}")
    print(f"SNAP {out.status} temp={temp} {time.perf_counter() - t:.2f}s tokens={len(out.ids)}")
