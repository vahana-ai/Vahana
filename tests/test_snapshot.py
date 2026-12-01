"""Idea 5: the vahana_snapshot pytest plugin (B2, B3). Inner pytest runs use Vahana's tiny selftest models."""
import json
import os
import textwrap

import pytest
import torch  # noqa: F401 - imported before pytester's inner runs, which unload modules they import (torch can't reload)
import transformers.models.olmoe.modeling_olmoe  # noqa: F401

from vahana import decode, loader, pytest_plugin, receipt, selftest  # noqa: F401

def _plugin_args():
    from importlib.metadata import entry_points
    eps = entry_points()
    group = eps.select(group="pytest11") if hasattr(eps, "select") else eps.get("pytest11", [])
    return [] if any(e.value.startswith("vahana.pytest_plugin") for e in group) else ["-p", "vahana.pytest_plugin"]


pytest_plugins = ["pytester"] + _plugin_args()[1:]          # the fixture for this module's own frozen test

TEST = textwrap.dedent('''
    def test_answer(vahana_snapshot):
        out = vahana_snapshot({prompt!r}, model="selftest:olmoe", max_tokens={n}, temperature={t}, seed=3)
        assert len(out.ids) >= 1
        print("STATUS", out.status)
''')


def _write(pt, prompt="hello snapshot", n=6, t=0.0):
    pt.makepyfile(test_app=TEST.format(prompt=prompt, n=n, t=t))


def _run(pt, *args):
    return pt.runpytest_inprocess("-s", *_plugin_args(), *args)


def _snap(pt):
    d = pt.path / "__vahana_snapshots__"
    files = sorted(d.iterdir())
    assert len(files) == 1
    return files[0]


@pytest.fixture(autouse=True)
def _no_ci(monkeypatch):
    monkeypatch.delenv("CI", raising=False)


@pytest.mark.parametrize("t", [0.0, 0.8])
def test_record_then_verify(pytester, t):
    _write(pytester, t=t)
    r = _run(pytester)
    r.assert_outcomes(passed=1)
    assert "STATUS recorded" in r.stdout.str()
    r = _run(pytester)
    r.assert_outcomes(passed=1)
    assert "STATUS verified" in r.stdout.str()


def test_changed_prompt_or_settings_fail(pytester):
    _write(pytester)
    _run(pytester).assert_outcomes(passed=1)
    _write(pytester, prompt="hello snapshot!")
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    assert "the prompt changed" in r.stdout.str()
    _write(pytester, n=7)
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    assert "settings changed" in r.stdout.str()
    _run(pytester, "--vahana-update").assert_outcomes(passed=1)        # re-record, then it passes again
    _run(pytester).assert_outcomes(passed=1)


def test_changed_answer_names_step_and_tokens(pytester):
    from vahana import receipt
    _write(pytester, t=0.8)
    _run(pytester).assert_outcomes(passed=1)
    f = _snap(pytester)
    o = json.loads(f.read_text())
    rec = o["receipt"]
    rec["output_ids"][2] = (rec["output_ids"][2] + 1) % 512      # what another model / version would have said
    rec["receipt_id"] = receipt._body_id(rec)
    f.write_text(json.dumps(o))
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    out = r.stdout.str()
    assert "the model's answer changed" in out and "first differing step: 2" in out
    assert "recorded token" in out and "token now" in out


def test_changed_weights_fail(pytester, tmp_path, monkeypatch):
    """The same test against a checkpoint whose weights changed after recording: the logits differ, it fails.
    (The edited copy goes to a second directory: Windows cannot rewrite a file the loaded model has mapped.)"""
    import shutil

    from safetensors.torch import load_file, save_file
    cfg, m = selftest.build("olmoe")
    a, b = tmp_path / "a", tmp_path / "b"
    m.save_pretrained(str(a), safe_serialization=True)
    shutil.copytree(a, b)
    f = next(p for p in b.iterdir() if p.suffix == ".safetensors")
    w = load_file(str(f))
    k = next(n for n in w if n.endswith("lm_head.weight"))
    w[k] = (w[k].float() * 1.01).to(w[k].dtype)
    save_file(w, str(f), metadata={"format": "pt"})
    pytester.makepyfile(test_app=textwrap.dedent('''
        import os
        def test_answer(vahana_snapshot):
            vahana_snapshot("weights", model=os.environ["SNAP_MODEL"], max_tokens=5, name="w")
    '''))
    monkeypatch.setenv("SNAP_MODEL", str(a))
    _run(pytester).assert_outcomes(passed=1)
    _run(pytester).assert_outcomes(passed=1)                          # unchanged weights: verified
    monkeypatch.setenv("SNAP_MODEL", str(b))
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    assert "the model's answer changed" in r.stdout.str()


def test_missing_snapshot_fails_on_ci(pytester, monkeypatch):
    _write(pytester)
    monkeypatch.setenv("CI", "true")
    r = _run(pytester)
    r.assert_outcomes(failed=1)
    assert "no snapshot recorded" in r.stdout.str()


def test_frozen_snapshot_from_the_laptop(vahana_snapshot):                    # B3: recorded once, checked on CI
    out = vahana_snapshot("Vahana answers the same on every machine.", model="selftest:olmoe", max_tokens=8,
                          temperature=0.7, top_p=0.9, seed=11, name="frozen")
    assert out.status == "verified" or not os.environ.get("CI")
