# Idea 4: lockstep LLM NPCs (demo)

**Why.** Lockstep multiplayer games send only player inputs; every client simulates the world itself, so every client
must compute exactly the same thing. Sampled LLM dialogue normally breaks that (different GPUs give different tokens),
and determinism and multiplayer state sync are named open problems for LLM NPCs. With Vahana every machine computes
the same bits, so an NPC can talk in lockstep.

**Run.** `examples/lockstep_npc.py`: Brannoc the blacksmith answers 10 traveller lines, sampled at T=0.8 with a seed
derived from the turn and the player's input. Each turn's running hash covers every generated token and every logit
bit. OLMoE-1B-7B, Vahana 1.5.0.

**Results (2026-12-02).** No bars were pre-registered: this is a demo, not a claim beyond those measured elsewhere.
- Laptop RTX 3050 Ti vs laptop CPU: in lockstep for all 10 turns (laptop_gpu.jsonl, laptop_cpu.jsonl).
- Laptop RTX 3050 Ti vs a server's NVIDIA H100 NVL: in lockstep for all 10 turns (h100_gpu.jsonl).
- A player whose seed differs at turn 4 (`--desync 4`) is caught at turn 4 exactly, the first turn that differs
  (laptop_cpu_desync.jsonl).
- docs/lockstep.gif shows the laptop and the H100 side by side (make_gif.py, from these logs).
