"""D4: the vahana-receipt/1 spec, its schema, frozen test vectors and the standalone checker.

B1 the JSON Schema accepts every valid vector and live receipt and rejects the malformed vectors; B2 the stdlib checker
reproduces receipt_id and agrees with `vahana verify` (format, intact, stops); B3 the checker's sampler equals
Vahana's on 10,000 draws; B4 with logits the checker finds the right step; B5 the frozen attention-model vectors
verify with the model on every platform."""
import json
import os

import numpy as np
import pytest
import torch

from vahana import decode, loader, receipt, receipt_check, selftest

VEC = os.path.join(os.path.dirname(__file__), "vectors", "receipt-1")
MAN = json.load(open(os.path.join(VEC, "manifest.json"), encoding="utf-8"))
SCHEMA = json.load(open(os.path.join(os.path.dirname(receipt.__file__), "schemas", "receipt-1.schema.json"),
                        encoding="utf-8"))
# A rule that compares two fields; JSON Schema cannot express it (the spec and the checker do).
CROSS_FIELD = {"d08_rows_mismatch.json"}


def _load(name):
    with open(os.path.join(VEC, name), encoding="utf-8") as f:
        return json.load(f)


def _ids(v):
    return v["receipt"]


VECTORS = MAN["vectors"]
_models = {}


def _model(fam):
    if fam not in _models:
        _, m = selftest.build(fam)
        _models[fam] = loader.prepare(m)[0]
    return _models[fam]


def test_manifest_covers_the_spec():
    names = [v["receipt"] for v in VECTORS]
    assert len(names) == len(set(names)) >= 25
    assert sum(1 for v in VECTORS if v["expect"]["format"] is False) >= 9      # B1: at least 8 kinds of damage


# ----------------------------------------------------------------------------------------------------------- B1
@pytest.mark.parametrize("v", VECTORS, ids=_ids)
def test_schema_on_vectors(v):
    jsonschema = pytest.importorskip("jsonschema")
    errs = list(jsonschema.Draft202012Validator(SCHEMA).iter_errors(_load(v["receipt"])))
    if v["expect"]["format"]:
        assert not errs, [e.message for e in errs]
    elif v["receipt"] in CROSS_FIELD:
        assert not errs                                    # documented: only the checker can catch it
    else:
        assert errs


@pytest.mark.parametrize("fam,temp,stop", [("olmoe", 0.0, None), ("olmoe", 0.7, "eos"), ("olmoe", 0.7, "client"),
                                           ("qwen3_5_moe_text", 0.9, None), ("deepseek_v3", 0.0, "eos")])
def test_schema_on_live_receipts(fam, temp, stop):
    jsonschema = pytest.importorskip("jsonschema")
    m = _model(fam)
    smp = receipt.make_sampler(temp, 0.9, 3)
    ids = torch.tensor([[3, 1, 4, 1, 5, 9]])
    r = decode.generate(m, ids, max_new_tokens=5, return_logits=True, sampler=smp, graph=False)
    out = r["ids"].view(-1).tolist()
    eos = out[2] if stop == "eos" else None
    if stop == "client":
        r = {"ids": r["ids"][:, :2], "logits": r["logits"][:, :2]}
        out = out[:2]
    elif stop == "eos":
        r = {"ids": r["ids"][:, :3], "logits": r["logits"][:, :3]}
        out = out[:3]
    s = None if smp is None else receipt.ExactSampler(smp.temperature, smp.top_p, smp.seed)
    rec = receipt.make(m, None, ids, r, 5, eos, s, stop=stop or receipt.stop_reason(out, 5, eos))
    errs = list(jsonschema.Draft202012Validator(SCHEMA).iter_errors(json.loads(json.dumps(rec))))
    assert not errs, [e.message for e in errs]
    assert receipt_check.check(rec)["ok"]


# ----------------------------------------------------------------------------------------------------------- B2
@pytest.mark.parametrize("v", VECTORS, ids=_ids)
def test_checker_structural_verdicts(v):
    rec, want = _load(v["receipt"]), v["expect"]
    r = receipt_check.check(rec)
    assert r["checks"]["format"] == want["format"], r
    if not want["format"]:
        assert not r["ok"] and r["errors"]
        return
    assert receipt_check.receipt_id(rec) == receipt._body_id(rec)                # own serializer == json.dumps
    assert r["checks"]["intact"] == want["intact"]
    assert r["checks"]["stops"] == want["stops"]
    assert r["checks"]["weights_named"] == (rec["model"]["fingerprint"] is not None)


@pytest.mark.parametrize("v", [v for v in VECTORS if v["expect"]["model_verify"] is not None], ids=_ids)
def test_vahana_verify_agrees_and_frozen_vectors_verify(v):                # B2 agreement, B5 frozen vectors
    rec, want = _load(v["receipt"]), v["expect"]
    res = receipt.verify(_model(v["family"]), rec)
    mine = receipt_check.check(rec)
    for k in ("format", "intact", "stops"):
        if k in res["checks"]:
            assert res["checks"][k] == mine["checks"][k], (k, res, mine)
    assert res["ok"] == want["model_verify"], res
    if v["receipt"].startswith("d13"):
        assert res["first_bad_step"] == 0


# ----------------------------------------------------------------------------------------------------------- B3
def test_sampler_from_spec_matches_10000_draws():
    rs = np.random.RandomState(2026)
    bad = 0
    for k in range(10000):
        V = int(rs.choice([2, 3, 7, 64, 512, 4096])) if k % 10 else int(rs.randint(2, 40))
        lg = (rs.standard_normal(V) * rs.choice([0.01, 1, 3, 30])).astype(np.float32)
        if k % 7 == 0:
            lg[rs.randint(V)] = lg.max()
        if k % 11 == 0:
            lg[: V // 2] = lg[0]
        T = float(rs.choice([0.05, 0.3, 0.7, 1.0, 2.0, 5.0]))
        P = float(rs.choice([0.01, 0.1, 0.5, 0.9, 0.95, 1.0]))
        u = receipt._uniform(k, k % 17, 0)
        assert u == receipt_check.uniform(k, k % 17, 0)
        bad += receipt.sample_row(lg, T, P, u) != receipt_check.sample_row([float(x) for x in lg], T, P, u)
    assert bad == 0


def test_texp_from_spec_is_bit_identical():
    for z in np.linspace(-800, 0, 4001):
        assert float(receipt.texp(float(z))) == receipt_check.texp(float(z))


def test_canonical_json_fuzz():
    import random
    random.seed(7)
    for i in range(3000):
        s = "".join(chr(random.choice([random.randint(0, 0x7F), random.randint(0x80, 0xD7FF),
                                       random.randint(0x10000, 0x10FFFF)])) for _ in range(5))
        f = random.choice([random.random() * 10 ** random.randint(-8, 20), float(random.randint(0, 100))])
        o = {s: [f, s, i, None, True], "a": {"z": -i}}
        assert receipt_check.canonical(o) == json.dumps(o, sort_keys=True, separators=(",", ":"))


# ----------------------------------------------------------------------------------------------------------- B4
@pytest.mark.parametrize("v", [v for v in VECTORS if v.get("logits") and v["expect"]["format"]], ids=_ids)
def test_checker_with_logits(v):
    rec, want = _load(v["receipt"]), v["expect"]
    r = receipt_check.check(rec, receipt_check.load_logits(os.path.join(VEC, v["logits"])))
    assert r["checks"]["logits"] == want["logits"], r
    assert r["checks"]["tokens"] == want["tokens"], r
    assert r["first_bad_step"] == want["first_bad_step"], r
    assert r["ok"] == all(want[k] for k in ("format", "intact", "stops", "logits", "tokens"))


def test_cli_exit_codes(capsys):
    assert receipt_check.main([os.path.join(VEC, "v02_olmoe_sampled_length.json"), "--logits",
                               os.path.join(VEC, "v02_olmoe_sampled_length.logits.json")]) == 0
    assert "PASS" in capsys.readouterr().out
    assert receipt_check.main([os.path.join(VEC, "d02_edited_token_not_rehashed.json")]) == 1
    assert receipt_check.main([os.path.join(VEC, "d05_missing_logits.json")]) == 1
    from vahana.cli import main
    assert main(["check", os.path.join(VEC, "v01_olmoe_greedy_length.json")]) == 0


def test_checker_imports_only_the_standard_library():
    import ast
    src = open(receipt_check.__file__, encoding="utf-8").read()
    mods = set()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, ast.Import):
            mods |= {a.name.split(".")[0] for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            assert n.level == 0, "no relative imports: the file must work on its own"
            mods.add(n.module.split(".")[0])
    import sys
    assert mods <= set(sys.stdlib_module_names) | {"__future__"}, mods
