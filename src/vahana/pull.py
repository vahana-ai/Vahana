"""vahana pull (D3): download a model from the Hugging Face Hub, after checking it will run here.

    vahana pull REPO [--dir DIR] [--revision REV] [--dry-run] [--force] [--gpu-budget GB]

Before any weights are downloaded: the repo's config.json and safetensors headers (read over HTTP) give the
architecture, the quantization, the expert / non-expert bytes and `vahana doctor`'s plan for this machine. It refuses
when the disk lacks the space (exit 2; --force overrides). Then it downloads only what Vahana reads: the safetensors
shards, the config and the tokenizer files (no .bin / .pt / .gguf copies, no original/ or other subfolders).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys

KEEP = re.compile(r"^(config\.json|generation_config\.json|model\.safetensors\.index\.json|[^/]*\.safetensors|"
                  r"tokenizer\.json|tokenizer_config\.json|tokenizer\.model|special_tokens_map\.json|"
                  r"added_tokens\.json|vocab\.json|vocab\.txt|merges\.txt|chat_template\.jinja|chat_template\.json|"
                  r"preprocessor_config\.json)$")


def select(files: dict[str, int], index: dict | None) -> dict[str, int]:
    """The files Vahana reads, from {path in repo: size}: the shards the index names (or every top-level
    .safetensors without an index), plus config and tokenizer files. Nothing in subfolders."""
    shards = set(index["weight_map"].values()) if index else None
    out = {}
    for f, n in files.items():
        if "/" in f or not KEEP.match(f):
            continue
        if f.endswith(".safetensors") and shards is not None and f not in shards:
            continue
        out[f] = n
    return out


def verdict(cfg: dict) -> tuple[bool, str]:
    """(supported, why) from config.json: the architecture (Vahana's families) and the quantization."""
    from .selftest import FAMILIES
    tc = cfg.get("text_config", cfg)
    mt = tc.get("model_type") or cfg.get("model_type")
    fams = set(FAMILIES) | {"qwen3_5_moe"}
    if mt not in fams and cfg.get("model_type") not in fams:
        return False, f"architecture {mt!r} is not one of Vahana's {len(FAMILIES)} families (see `vahana selftest`)"
    q = cfg.get("quantization_config") or tc.get("quantization_config")
    if q:
        meth = q.get("quant_method")
        fmt = q.get("format") or next((g.get("format") for g in (q.get("config_groups") or {}).values()
                                       if isinstance(g, dict)), None)
        if meth == "compressed-tensors" and fmt == "pack-quantized":
            return True, f"{mt}, compressed-tensors int4 (w4a16): exact 4-bit"
        return False, f"{mt}, quantized as {meth}{' ' + fmt if fmt else ''}: not supported yet (bf16/fp16 and " \
                      f"compressed-tensors int4 are)"
    return True, f"{mt}, {cfg.get('torch_dtype') or cfg.get('dtype') or 'bf16'} weights"


def remote(repo: str, revision: str | None = None) -> dict:
    """Everything about a Hub repo that `pull` needs, without downloading weights."""
    from huggingface_hub import HfApi, get_safetensors_metadata, hf_hub_download
    api = HfApi()
    info = api.model_info(repo, revision=revision, files_metadata=True)
    files = {s.rfilename: int(s.size or 0) for s in info.siblings}
    cfg = json.load(open(hf_hub_download(repo, "config.json", revision=revision)))
    index = None
    if "model.safetensors.index.json" in files:
        index = json.load(open(hf_hub_download(repo, "model.safetensors.index.json", revision=revision)))
    meta = get_safetensors_metadata(repo, revision=revision)
    from .doctor import sizes
    tensors = ((n, t.data_offsets, t.shape) for fm in meta.files_metadata.values() for n, t in fm.tensors.items())
    m = sizes(cfg, tensors, repo)
    keep = select(files, index)
    return {"repo": repo, "sha": info.sha, "cfg": cfg, "files": files, "keep": keep, "model": m,
            "skipped": {f: n for f, n in files.items() if f not in keep}}


def _free_gb(path: str) -> float:
    p = os.path.abspath(path)
    while not os.path.exists(p):
        p = os.path.dirname(p)
    return shutil.disk_usage(p).free / 2**30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("vahana pull")
    ap.add_argument("repo", help="Hugging Face repo id, e.g. allenai/OLMoE-1B-7B-0924")
    ap.add_argument("--dir", default=None, help="where to put it (default: ./models/<repo name>)")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--dry-run", action="store_true", help="check and plan only; download nothing")
    ap.add_argument("--force", action="store_true", help="download even if unsupported or the disk looks too small")
    ap.add_argument("--gpu-budget", type=float, default=None)
    a = ap.parse_args(argv)
    from .doctor import _gb, machine, plan
    try:
        r = remote(a.repo, a.revision)
    except Exception as e:  # noqa: BLE001 - say what went wrong in one line
        name = type(e).__name__
        msg = str(e).splitlines()[0][:200] if str(e) else name
        if "GatedRepo" in name or "401" in msg or "403" in msg:
            why = "the repo is gated or private: accept its terms on huggingface.co, then `hf auth login`"
        elif "RepositoryNotFound" in name or "404" in msg:
            why = "no such repo (check the name)"
        elif "NotASafetensorsRepo" in name or "safetensors" in msg.lower():
            why = "the repo has no safetensors weights (Vahana reads safetensors only)"
        else:
            why = f"{name}: {msg}"
        print(f"vahana pull {a.repo}: {why}")
        return 2
    ok, why = verdict(r["cfg"])
    m, keep = r["model"], r["keep"]
    need = sum(keep.values())
    dest = a.dir or os.path.join("models", a.repo.split("/")[-1])
    free = _free_gb(dest)
    mc = machine(probe=False)
    pl = plan(m, mc, a.gpu_budget, None)
    print(f"vahana pull {a.repo} @ {r['sha'][:12]}")
    print(f"  model     {why}")
    print(f"            {m['layers']} layers, {m['experts']} experts, top-{m['top_k']}: non-expert "
          f"{_gb(m['nonexpert_bytes'])}, experts {_gb(m['expert_bytes'])}, an average token reads "
          f"{_gb(m['active_expert_bytes'])} of experts")
    print(f"  download  {len(keep)} files, {_gb(need)}" + (f" (skipping {len(r['skipped'])} files, "
                                                           f"{_gb(sum(r['skipped'].values()))}, Vahana does not read)"
                                                           if r["skipped"] else ""))
    print(f"  disk      {free:.1f} GB free at {os.path.abspath(dest)}")
    print(f"  here      device={pl['device']}: non-expert in {pl['nonexpert_on']}, experts {pl['experts']}"
          + (f"; about {pl['est_tok_s']:.1f} tok/s decode (rough)" if pl.get("est_tok_s") else ""))
    if not ok and not a.force:
        print("  verdict   NOT SUPPORTED: nothing downloaded (--force downloads anyway)")
        return 2
    if need / 2**30 + 1.0 > free and not a.force:
        print(f"  verdict   NOT ENOUGH DISK: needs {_gb(need)} + 1 GB headroom; nothing downloaded (--force overrides)")
        return 2
    if a.dry_run:
        print("  verdict   ok (dry run: nothing downloaded)")
        return 0
    from huggingface_hub import snapshot_download
    path = snapshot_download(a.repo, revision=r["sha"], local_dir=dest, allow_patterns=sorted(keep))
    print(f"  done      {path}\n  next      vahana run {path} --prompt \"...\"    (vahana doctor {path} for speeds)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
