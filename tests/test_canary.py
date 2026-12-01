"""D7: vahana canary on the CPU. B1 a clean run passes; B2 injected bit flips that change the output are caught and
the report names the family; B4 the JSON report and exit code."""
import json

import pytest
import torch

from vahana import canary


def test_sampler_reference():
    assert canary.sampler_check() == canary.SAMPLER_REF


def test_clean_run_passes(tmp_path):                                       # B1, B4
    out = tmp_path / "r.json"
    assert canary.main(["--device", "cpu", "--json", str(out)]) == 0
    rep = json.loads(out.read_text())
    assert rep["ok"] and rep["devices"]["cpu"]["ok"] and rep["inject"] is None
    checks = rep["devices"]["cpu"]["checks"]
    assert set(checks) == {f"model:{f}" for f in canary.DEFAULT_FAMILIES}
    assert rep["sampler"]["ok"] and rep["sampler"]["hash"] == canary.SAMPLER_REF
    assert all(c["ok"] and c["hash"] == c["want"] for c in checks.values())
    assert {"name", "platform", "machine", "torch", "transformers", "vahana"} <= set(rep["host"])


@pytest.mark.parametrize("fam", canary.DEFAULT_FAMILIES)
def test_logit_flip_caught(fam):                                           # B2: the lowest bit, in the final logits
    rep = canary.run(["cpu"], [fam], inject_site="logits", log=lambda *_: None)
    assert not rep["ok"]
    assert not rep["devices"]["cpu"]["checks"][f"model:{fam}"]["ok"]
    assert rep["sampler"]["ok"]                                             # the report names what failed, only that


@pytest.mark.parametrize("site", canary.SITES)
@pytest.mark.parametrize("fam", ["olmoe", "deepseek_v3", "qwen3_5_moe_text"])
def test_high_bit_flip_caught(site, fam):                                  # B2: an exponent bit at every site
    h = canary.model_check(fam, __import__("torch").device("cpu"), site, bit=14)
    assert h != canary.model_check(fam, __import__("torch").device("cpu"))


def test_exit_code_and_report_on_failure(tmp_path):                        # B4
    out = tmp_path / "r.json"
    assert canary.main(["--device", "cpu", "--families", "olmoe", "--inject", "logits", "--json", str(out)]) == 1
    rep = json.loads(out.read_text())
    assert rep["ok"] is False and rep["inject"] == {"site": "logits", "bit": 0}
    assert rep["devices"]["cpu"]["checks"]["model:olmoe"]["ok"] is False


def test_injection_must_fire():
    import torch
    from vahana import loader, selftest
    cfg, m = selftest.build("olmoe")
    model, _ = loader.prepare(m)
    with pytest.raises(KeyError):
        canary._site_module(torch.nn.Sequential(), "expert")
    assert canary._site_module(model, "expert") is not None


def test_bit_outside_dtype_is_rejected():                                  # review: no silent no-op flips
    t = torch.ones(4, dtype=torch.bfloat16)
    with pytest.raises(ValueError):
        canary._flip_bit(t, bit=16)
    canary._flip_bit(t, index=1, bit=15)
    assert t[1].item() == -1.0


def test_non_contiguous_injection_is_rejected():
    t = torch.ones(4, 6, dtype=torch.bfloat16).t()
    with pytest.raises(ValueError):
        canary._flip_bit(t, bit=3)


def test_unknown_family_and_bit_are_argument_errors():
    with pytest.raises(SystemExit):
        canary.main(["--device", "cpu", "--families", "olmo"])
    with pytest.raises(SystemExit):
        canary.main(["--device", "cpu", "--inject", "logits", "--bit", "40"])
