"""Diagnostics: VAHANA_TIMING=1 prints timing lines on stderr (server requests, prefix lookups, engine prefills)."""
import os
import sys
import time


def tlog(msg: str) -> None:
    if os.environ.get("VAHANA_TIMING"):
        print(f"[timing {time.perf_counter():.3f}] {msg}", file=sys.stderr, flush=True)
