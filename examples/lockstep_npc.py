"""Lockstep LLM NPCs: two players' machines run the same sampled NPC dialogue and agree token for token.

Lockstep multiplayer games only send player inputs; every client simulates the world itself and must compute the
same thing, which sampled LLM output normally breaks (different GPUs, drivers and batch shapes give different
tokens). With Vahana every client computes the same bits, so an NPC can talk in lockstep: a laptop GPU and a CPU-only
machine produce the same lines, and a running hash shows it each turn.

    python examples/lockstep_npc.py MODEL_DIR --device cuda --out gpu.jsonl
    python examples/lockstep_npc.py MODEL_DIR --device cpu  --out cpu.jsonl
    python examples/lockstep_npc.py --compare gpu.jsonl cpu.jsonl

Each turn's seed comes from the game state (turn number and the player's input), as a lockstep game would derive it.
`--desync N` changes one seed at turn N on purpose, to show the hash catching it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time

NPC = ("You are Brannoc, the gruff blacksmith of the hill village of Vahana. You answer travellers in one or two short "
       "sentences, in character.")
PLAYER_LINES = ["Good morning! Can you fix my sword?", "How much will that cost me?", "That is expensive. Any discount?",
                "Fine. What happened to the old mill?", "Are the roads to the capital safe?",
                "Have you seen a woman with a red cloak?", "Where should I sleep tonight?",
                "Do you sell arrows as well?", "Tell me a rumour.", "Farewell, smith."]


def turn_seed(turn: int, line: str) -> int:
    return int.from_bytes(hashlib.sha256(f"{turn}|{line}".encode()).digest()[:4], "little")


def play(model_dir: str, device: str, out: str, turns: int, desync: int | None, max_tokens: int) -> None:
    import torch

    from vahana import decode, loader, receipt
    from transformers import AutoTokenizer
    m, _ = loader.load(model_dir, device=device, log=lambda *a: None)
    tok = AutoTokenizer.from_pretrained(model_dir)
    dev = m._vahana_device
    eos = tok.eos_token_id
    history = f"{NPC}\n\n"
    running = hashlib.sha256(b"vahana-lockstep/1")
    with open(out, "w", encoding="utf-8") as f:
        for t in range(turns):
            line = PLAYER_LINES[t % len(PLAYER_LINES)]
            history += f"Traveller: {line}\nBrannoc:"
            seed = turn_seed(t, line) + (1 if desync is not None and t == desync else 0)
            ids = tok(history, return_tensors="pt").input_ids.to(dev)
            stop = tok("\n", add_special_tokens=False).input_ids[-1]
            t0 = time.perf_counter()
            r = decode.generate(m, ids, max_new_tokens=max_tokens, sampler=receipt.ExactSampler(0.8, 0.95, seed),
                                eos_token_id=[x for x in (eos, stop) if x is not None], return_logits=True,
                                graph=dev.type == "cuda")
            out_ids = [int(x) for x in r["ids"].view(-1).tolist()]
            text = tok.decode(out_ids, skip_special_tokens=True).strip()
            history += f" {text}\n"
            running.update(json.dumps(out_ids).encode())
            running.update(r["logits"].float().cpu().numpy().tobytes())     # every logit bit, not just the tokens
            rec = {"turn": t, "player": line, "npc": text, "tokens": out_ids, "seed": seed,
                   "hash": running.hexdigest()[:16], "seconds": round(time.perf_counter() - t0, 2), "device": device}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{device} turn {t}  {rec['hash']}]  Traveller: {line}\n    Brannoc: {text}", flush=True)


def compare(a: str, b: str) -> int:
    ra = [json.loads(x) for x in open(a, encoding="utf-8")]
    rb = [json.loads(x) for x in open(b, encoding="utf-8")]
    for x, y in zip(ra, rb):
        same = x["hash"] == y["hash"]
        print(f"turn {x['turn']}: {x['device']} {x['hash']}  {y['device']} {y['hash']}  {'in sync' if same else 'DESYNC'}")
        if not same:
            print(f"  first desync at turn {x['turn']}: {x['npc']!r} vs {y['npc']!r}")
            return 1
    print(f"in lockstep for all {min(len(ra), len(rb))} turns")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("lockstep_npc")
    ap.add_argument("model", nargs="?")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="lockstep.jsonl")
    ap.add_argument("--turns", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument("--desync", type=int, default=None, help="change the seed at this turn (to show detection)")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    a = ap.parse_args(argv)
    if a.compare:
        return compare(*a.compare)
    play(a.model, a.device, a.out, a.turns, a.desync, a.max_tokens)
    return 0


if __name__ == "__main__":
    sys.exit(main())
