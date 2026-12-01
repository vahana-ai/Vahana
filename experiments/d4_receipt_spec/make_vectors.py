"""Generate the frozen vahana-receipt/1 test vectors (D4) into tests/vectors/receipt-1/.

Valid receipts come from the selftest's tiny models (numpy-seeded weights), each with its logits as a vahana-logits/1
file. Damaged receipts are copies with one thing wrong and the verdict a checker must give. Run once; the output is
committed and never regenerated silently (tests check the vectors, not this script).

    python experiments/d4_receipt_spec/make_vectors.py
"""
import copy
import json
import os
import struct
import sys
import tempfile

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "src"))
from vahana import decode, loader, receipt, receipt_check, selftest  # noqa: E402

OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "vectors", "receipt-1")
PROMPT = [5, 17, 42, 99, 3, 250, 7, 64]


def model(fam):
    cfg, m = selftest.build(fam)
    mm, _ = loader.prepare(m)
    return cfg, m, mm


def fp_of(m):
    """A real headers fingerprint of the tiny model, saved to a temporary directory."""
    with tempfile.TemporaryDirectory() as d:
        m.save_pretrained(d, safe_serialization=True)
        return receipt.fingerprint(d)


def gen(mm, max_new, sampler=None, eos=None):
    ids = torch.tensor([PROMPT])
    return decode.generate(mm, ids, max_new_tokens=max_new, eos_token_id=eos, return_logits=True, sampler=sampler,
                           graph=False)


def rows_of(lg):
    a = lg.reshape(-1, lg.shape[-1]).float().contiguous().numpy().astype("<f4")
    return [a[i].tobytes() for i in range(a.shape[0])]


def write(name, rec, rows=None, expect=None, note=""):
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1)
    ent = {"receipt": name + ".json", "note": note, "expect": expect}
    if rows is not None:
        with open(os.path.join(OUT, name + ".logits.json"), "w", encoding="utf-8") as f:
            json.dump(receipt_check.dump_logits(rows), f)
        ent["logits"] = name + ".logits.json"
    return ent


def scrub(rec):
    """produced_on without anything machine-specific beyond the platform (vectors are public)."""
    p = rec["produced_on"]
    rec["produced_on"] = {k: p[k] for k in ("vahana", "transformers", "torch", "device", "platform", "machine")
                          if k in p}
    rec["receipt_id"] = receipt._body_id(rec)
    return rec


def make(mm, fam, res, max_new, eos, smp, fp, stop):
    s = None if smp is None else receipt.ExactSampler(smp.temperature, smp.top_p, smp.seed)
    rec = receipt.make(mm, None, torch.tensor([PROMPT]), res, max_new, eos, s, fp=fp, stop=stop)
    return scrub(rec)


def main():
    man = []
    ok = {"format": True, "intact": True, "stops": True, "logits": True, "tokens": True, "first_bad_step": None}
    cfg, m, mm = model("olmoe")
    fp = fp_of(m)

    # v01 greedy, length
    r = gen(mm, 6)
    v01 = make(mm, "olmoe", r, 6, None, None, fp, "length")
    man.append(write("v01_olmoe_greedy_length", v01, rows_of(r["logits"]), {**ok, "model_verify": True},
                     "attention model, greedy, stopped at max_new_tokens") | {"family": "olmoe"})
    rows01 = rows_of(r["logits"])

    # v02 sampled, length
    smp = receipt.ExactSampler(0.7, 0.9, 11)
    r = gen(mm, 8, sampler=smp)
    v02 = make(mm, "olmoe", r, 8, None, smp, fp, "length")
    rows02 = rows_of(r["logits"])
    man.append(write("v02_olmoe_sampled_length", v02, rows02, {**ok, "model_verify": True},
                     "exact sampler T=0.7 top_p=0.9 seed=11") | {"family": "olmoe"})

    # v03 greedy, eos (EOS = the third greedy token, plus an unused id)
    eos = sorted([v01["output_ids"][2], 500])
    r = gen(mm, 6, eos=eos)
    v03 = make(mm, "olmoe", r, 6, eos, None, fp, receipt.stop_reason(r["ids"].view(-1).tolist(), 6, eos))
    assert v03["decoding"]["stop"] == "eos", v03["output_ids"]
    man.append(write("v03_olmoe_greedy_eos", v03, rows_of(r["logits"]), {**ok, "model_verify": True},
                     "ends on an EOS token (eos_token_id is a sorted list)") | {"family": "olmoe"})

    # v04 sampled, client stop after 3 of 8 tokens (a stop string)
    smp = receipt.ExactSampler(1.3, 0.95, 4242)
    r = gen(mm, 8, sampler=smp)
    cut = {"ids": r["ids"][:, :3], "logits": r["logits"][:, :3]}
    v04 = make(mm, "olmoe", cut, 8, None, smp, fp, "client")
    man.append(write("v04_olmoe_sampled_client_stop", v04, rows_of(cut["logits"]), {**ok, "model_verify": True},
                     "the caller stopped after 3 tokens (stop: client)") | {"family": "olmoe"})

    # v08 legacy shape: no decoding.stop (receipts from 1.2 to 1.4.0)
    leg = copy.deepcopy(v01)
    del leg["decoding"]["stop"]
    leg["receipt_id"] = receipt._body_id(leg)
    man.append(write("v08_olmoe_legacy_no_stop", leg, rows01, {**ok, "model_verify": True},
                     "a receipt made before 1.4.1 (no stop field)") | {"family": "olmoe"})

    # v05 qwen3_moe, T=1.0 top_p=1.0 (whole-number floats in canonical JSON), null fingerprint
    _, m5, mm5 = model("qwen3_moe")
    smp = receipt.ExactSampler(1.0, 1.0, 0)
    r = gen(mm5, 5, sampler=smp)
    v05 = make(mm5, "qwen3_moe", r, 5, None, smp, None, "length")
    man.append(write("v05_qwen3_moe_sampled_unit_floats_null_fp", v05, rows_of(r["logits"]),
                     {**ok, "model_verify": True}, "temperature 1.0 and top_p 1.0 must serialize as 1.0; "
                     "fingerprint null (weights not named)") | {"family": "qwen3_moe"})

    # v06 deepseek_v3 (MLA), greedy
    _, m6, mm6 = model("deepseek_v3")
    r = gen(mm6, 5)
    v06 = make(mm6, "deepseek_v3", r, 5, None, None, fp_of(m6), "length")
    man.append(write("v06_deepseek_v3_greedy", v06, rows_of(r["logits"]), {**ok, "model_verify": True},
                     "multi-head latent attention") | {"family": "deepseek_v3"})

    # v07 qwen3.5 (linear attention): checked at the logits level only (model bits differ across transformers)
    _, m7, mm7 = model("qwen3_5_moe_text")
    smp = receipt.ExactSampler(0.8, 0.9, 7)
    r = gen(mm7, 5, sampler=smp)
    v07 = make(mm7, "qwen3_5_moe_text", r, 5, None, smp, None, "length")
    man.append(write("v07_qwen3_5_sampled_logits_only", v07, rows_of(r["logits"]), {**ok, "model_verify": None},
                     "linear attention; re-running the model depends on the transformers version, so only the "
                     "logits-level checks are frozen") | {"family": "qwen3_5_moe_text"})

    # ---------------------------------------------------------------------------------------------- damaged
    bad_fmt = {"format": False, "intact": None, "stops": None, "logits": None, "tokens": None, "first_bad_step": None,
               "model_verify": False}

    def dmg(name, base, rows, fn, expect, note, rehash=True):
        t = copy.deepcopy(base)
        fn(t)
        if rehash:
            t["receipt_id"] = receipt._body_id(t)
        man.append(write(name, t, rows, expect, note) | {"family": "olmoe"})

    def tok(t):
        t["output_ids"][3] = (t["output_ids"][3] + 1) % cfg.vocab_size
    dmg("d01_edited_token_rehashed", v02, rows02, tok,
        {**ok, "tokens": False, "first_bad_step": 3, "model_verify": False},
        "token 3 changed and the id recomputed: well formed, but token 3 does not follow from its logits")
    dmg("d02_edited_token_not_rehashed", v02, rows02, tok,
        {**ok, "intact": False, "tokens": False, "first_bad_step": 3, "model_verify": False},
        "token 3 changed, id left alone: the edit shows", rehash=False)

    def step(t):
        s = t["logits"]["steps"][2]
        t["logits"]["steps"][2] = ("0" if s[0] != "0" else "1") + s[1:]
    dmg("d03_edited_step_digest", v02, rows02, step,
        {**ok, "logits": False, "first_bad_step": 2, "model_verify": False},
        "step 2's digest changed (id recomputed)")
    dmg("d04_wrong_format", v01, rows01, lambda t: t.__setitem__("format", "vahana-receipt/2"), bad_fmt,
        "an unknown format string")
    dmg("d05_missing_logits", v01, None, lambda t: t.pop("logits"), bad_fmt, "the logits field is missing")
    dmg("d06_extra_field", v01, rows01, lambda t: t.__setitem__("note", "trust me"), bad_fmt,
        "an unknown top-level field")
    dmg("d07_greedy_with_temperature", v01, rows01, lambda t: t["decoding"].__setitem__("temperature", 0.7), bad_fmt,
        "a greedy receipt carrying sampler settings")
    dmg("d08_rows_mismatch", v01, rows01, lambda t: t["logits"].__setitem__("rows", 5), bad_fmt,
        "logits.rows does not match output_ids")
    dmg("d09_top_p_over_one", v02, rows02, lambda t: t["decoding"].__setitem__("top_p", 1.5), bad_fmt,
        "top_p above 1")

    def eos_inside(t):
        t["decoding"]["eos_token_id"] = t["output_ids"][1]
    dmg("d10_eos_inside", v01, rows01, eos_inside,
        {**ok, "stops": False, "model_verify": False},
        "an EOS token before the end: generation should have stopped there")

    def client_on_eos(t):
        t["decoding"]["stop"] = "client"
    dmg("d11_client_stop_on_eos", v03, rows_of(gen(mm, 6, eos=eos)["logits"]), client_on_eos,
        {**ok, "stops": False, "model_verify": False}, "claims a caller stop but ends on EOS")

    def too_long(t):
        t["decoding"]["max_new_tokens"] = 4
    dmg("d12_longer_than_limit", v01, rows01, too_long, {**ok, "stops": False, "model_verify": False},
        "six tokens with max_new_tokens 4")

    def prompt(t):
        t["prompt_ids"][0] = 6
    dmg("d13_edited_prompt", v01, rows01, prompt, {**ok, "model_verify": False},
        "the prompt changed (id recomputed): well formed and consistent with the recorded logits, so only "
        "re-running the model catches it (at step 0)")

    dmg("d15_negative_token", v01, rows01, lambda t: t["output_ids"].__setitem__(0, -1), bad_fmt,
        "a negative token id")
    dmg("d16_uppercase_chain", v01, rows01, lambda t: t["logits"].__setitem__("chain", t["logits"]["chain"].upper()),
        bad_fmt, "hex must be lowercase")
    dmg("d17_empty_output", v01, rows01, lambda t: (t.__setitem__("output_ids", []),
                                                    t["logits"].__setitem__("rows", 0),
                                                    t["logits"].__setitem__("steps", [])), bad_fmt,
        "no output tokens")
    dmg("d18_unknown_sampler", v02, rows02, lambda t: t["decoding"].__setitem__("sampler", "top-k/1"), bad_fmt,
        "a sampler this format does not define")
    dmg("d19_float_seed", v02, rows02, lambda t: t["decoding"].__setitem__("seed", 11.5), bad_fmt,
        "the seed must be an integer")
    dmg("d20_unknown_fingerprint_mode", v01, rows01,
        lambda t: t["model"]["fingerprint"].__setitem__("mode", "partial"), bad_fmt, "an unknown fingerprint mode")

    # d14: the receipt is fine but the logits file has one value changed in step 4
    rows = list(rows02)
    b = bytearray(rows[4])
    v = struct.unpack_from("<f", b, 40)[0]
    struct.pack_into("<f", b, 40, v + 0.5)
    rows[4] = bytes(b)
    man.append(write("d14_edited_logit_value", v02, rows,
                     {**ok, "logits": False, "first_bad_step": 4, "model_verify": True},
                     "the receipt is genuine; the supplied logits differ at step 4 (logits from a different engine "
                     "or a fault)") | {"family": "olmoe"})

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"format": "vahana-receipt-vectors/1", "spec": "docs/receipt-spec.md", "prompt_ids": PROMPT,
                   "vectors": man}, f, indent=1)
    print(f"wrote {len(man)} vectors to {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
