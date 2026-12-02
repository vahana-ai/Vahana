"""D3 B1: `vahana pull --dry-run` for six public MoE repos; compares its byte counts with the Hub's file sizes.

    python experiments/d3_pull/dry_runs.py        (writes dry_runs.json and dry_runs.txt next to this file)
"""
import contextlib
import io
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from vahana import pull  # noqa: E402

REPOS = ["allenai/OLMoE-1B-7B-0924", "Qwen/Qwen3-30B-A3B", "RedHatAI/Qwen3-30B-A3B-quantized.w4a16",
         "NousResearch/Nous-Hermes-2-Mixtral-8x7B-DPO", "deepseek-ai/DeepSeek-V2-Lite", "openai/gpt-oss-20b"]


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    out, txt = [], []
    for repo in REPOS:
        buf = io.StringIO()
        try:
            r = pull.remote(repo)
            with contextlib.redirect_stdout(buf):
                code = pull.main([repo, "--dry-run"])
            shards = {f: n for f, n in r["files"].items() if f.endswith(".safetensors") and "/" not in f}
            ok, why = pull.verdict(r["cfg"])
            m = r["model"]
            out.append({"repo": repo, "exit": code, "supported": ok, "why": why,
                        "hub_safetensors_bytes": sum(shards.values()),
                        "header_tensor_bytes": m["expert_bytes"] + m["nonexpert_bytes"],
                        "download_bytes": sum(r["keep"].values()), "skipped": r["skipped"],
                        "expert_bytes": m["expert_bytes"], "nonexpert_bytes": m["nonexpert_bytes"]})
        except Exception as e:  # noqa: BLE001
            out.append({"repo": repo, "error": f"{type(e).__name__}: {e}"})
        txt.append(buf.getvalue() or f"{repo}: {out[-1].get('error')}\n")
        print(txt[-1], flush=True)
    json.dump(out, open(os.path.join(here, "dry_runs.json"), "w"), indent=1)
    open(os.path.join(here, "dry_runs.txt"), "w", encoding="utf-8").write("\n".join(txt))


if __name__ == "__main__":
    main()
