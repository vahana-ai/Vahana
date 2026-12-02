"""D3: vahana pull (offline: the Hub is replaced by fakes). B2 file selection, B3 disk refusal, the support verdict."""
import pytest

from vahana import pull

FILES = {
    "config.json": 900, "generation_config.json": 100, "model.safetensors.index.json": 30_000,
    "model-00001-of-00002.safetensors": 5_000_000_000, "model-00002-of-00002.safetensors": 2_000_000_000,
    "model-stale.safetensors": 1_000,                                   # not in the index: an old shard
    "pytorch_model-00001-of-00002.bin": 5_000_000_000, "consolidated.00.pt": 7_000_000_000,
    "original/consolidated.safetensors": 7_000_000_000, "gguf/model-Q4_K_M.gguf": 4_000_000_000,
    "tokenizer.json": 7_000_000, "tokenizer_config.json": 5_000, "special_tokens_map.json": 500,
    "chat_template.jinja": 3_000, "README.md": 9_000, ".gitattributes": 1_500, "LICENSE": 11_000,
}
INDEX = {"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}


def test_select_keeps_only_what_vahana_reads():                            # B2
    keep = pull.select(FILES, INDEX)
    assert set(keep) == {"config.json", "generation_config.json", "model.safetensors.index.json",
                         "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors", "tokenizer.json",
                         "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"}
    keep = pull.select({k: v for k, v in FILES.items() if k != "model.safetensors.index.json"}, None)
    assert "model-stale.safetensors" in keep and "original/consolidated.safetensors" not in keep


@pytest.mark.parametrize("cfg,ok", [
    ({"model_type": "olmoe"}, True),
    ({"model_type": "qwen3_moe", "quantization_config": {"quant_method": "compressed-tensors",
                                                         "format": "pack-quantized"}}, True),
    ({"model_type": "qwen3_moe", "quantization_config": {"quant_method": "compressed-tensors", "config_groups": {
        "group_0": {"format": "pack-quantized"}}}}, True),
    ({"model_type": "qwen3_moe", "quantization_config": {"quant_method": "fp8"}}, False),
    ({"model_type": "gpt_oss", "quantization_config": {"quant_method": "mxfp4"}}, False),
    ({"model_type": "llama"}, False),
    ({"model_type": "qwen3_5_moe", "text_config": {"model_type": "qwen3_5_moe_text"}}, True),
])
def test_verdict(cfg, ok):
    assert pull.verdict(cfg)[0] is ok


def _fake(monkeypatch, free_gb, cfg=None):
    m = {"name": "x", "type": "olmoe", "layers": 2, "experts": 4, "top_k": 2, "expert_bytes": 6e9,
         "nonexpert_bytes": 1e9, "active_expert_bytes": 3e9}
    keep = pull.select(FILES, INDEX)
    monkeypatch.setattr(pull, "remote", lambda repo, rev=None: {
        "repo": repo, "sha": "0" * 40, "cfg": cfg or {"model_type": "olmoe"}, "files": FILES, "keep": keep,
        "model": m, "skipped": {f: n for f, n in FILES.items() if f not in keep}})
    monkeypatch.setattr(pull, "_free_gb", lambda p: free_gb)
    import vahana.doctor as d
    monkeypatch.setattr(d, "machine", lambda probe=True: {"ram_available_gb": 16.0, "gpu": None,
                                                          "mem_bw_gbs": 20.0})
    calls = []
    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "snapshot_download", lambda *a, **k: calls.append(k) or "models/x")
    return calls


def test_refuses_without_disk_space(monkeypatch, capsys):                    # B3
    calls = _fake(monkeypatch, free_gb=3.0)
    assert pull.main(["org/x"]) == 2 and not calls
    assert "NOT ENOUGH DISK" in capsys.readouterr().out
    assert pull.main(["org/x", "--force"]) == 0 and len(calls) == 1
    assert set(calls[0]["allow_patterns"]) == set(pull.select(FILES, INDEX))


def test_dry_run_and_unsupported_download_nothing(monkeypatch, capsys):
    calls = _fake(monkeypatch, free_gb=500.0)
    assert pull.main(["org/x", "--dry-run"]) == 0 and not calls
    calls = _fake(monkeypatch, free_gb=500.0, cfg={"model_type": "llama"})
    assert pull.main(["org/x"]) == 2 and not calls
    assert "NOT SUPPORTED" in capsys.readouterr().out


def test_plan_for_a_dense_model_on_a_full_machine():
    """No expert bytes and no free RAM: the planner used to divide by zero (found with `vahana pull gpt2`)."""
    from vahana import doctor
    m = {"expert_bytes": 0, "nonexpert_bytes": 5e8, "active_expert_bytes": 0.0}
    pl = doctor.plan(m, {"ram_available_gb": 0.5, "gpu": None, "mem_bw_gbs": 20.0}, None, None)
    assert pl["experts"] == "resident in RAM" and pl["est_tok_s"] > 0
