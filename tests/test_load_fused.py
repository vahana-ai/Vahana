"""Checkpoints stored the way transformers 5 modules hold their weights (fused 3-D experts.gate_up_proj / down_proj,
one model.safetensors, no index; transformers 5.0-dev also named the Qwen3-MoE router mlp.router) must load and
compute the same bits as the per-expert original (found by `vahana pull` on hf-internal-testing tiny models)."""
import pytest
import torch
from safetensors.torch import save_file

from vahana import loader, selftest

IDS = torch.tensor([[5, 17, 42, 99, 3, 250, 7, 64]])


def _logits(m):
    with torch.no_grad():
        return m(IDS, use_cache=False).logits.float()


@pytest.mark.parametrize("fam,router", [("olmoe", False), ("qwen3_moe", True), ("mixtral", False)])
def test_fused_checkpoint_loads_exactly(fam, router, tmp_path):
    cfg, m = selftest.build(fam)
    sd = {k: v.contiguous() for k, v in m.state_dict().items()}           # the module's own (fused) layout
    assert any(k.endswith("experts.gate_up_proj") for k in sd), "this family keeps fused experts in the module"
    if router:
        sd = {k.replace(".mlp.gate.", ".mlp.router."): v for k, v in sd.items()}
    sd.pop("lm_head.weight", None) if cfg.tie_word_embeddings else None
    save_file(sd, str(tmp_path / "model.safetensors"), metadata={"format": "pt"})
    cfg.save_pretrained(str(tmp_path))
    want = _logits(loader.prepare(m)[0])
    got = _logits(loader.load(str(tmp_path), device="cpu", log=lambda *a: None)[0])
    assert torch.equal(want, got)
