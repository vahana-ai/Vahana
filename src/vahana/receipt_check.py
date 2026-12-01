"""A standalone checker for vahana-receipt/1 (D4), written from docs/receipt-spec.md.

Python standard library only: no numpy, no torch, no other Vahana module, so this one file can be copied into any
project. Without the model it checks that a receipt is well formed (`format`), unedited (`intact`) and stops where the
rules say (`stops`). Given the logits from any engine (a `vahana-logits/1` file, or rows of float32 values), it also
checks the step digests and chain (`logits`) and that every token follows from its step (`tokens`), re-implementing
the exact sampler in plain Python floats.

    python receipt_check.py RECEIPT.json [--logits LOGITS.json]      (or: vahana check ...)

Exit code 0 when every check that ran passed, 1 otherwise.
"""
from __future__ import annotations

import base64
import bisect
import hashlib
import json
import math
import re
import struct
import sys

FORMAT = "vahana-receipt/1"
SAMPLER = "vahana-exact-sampler/1"
LOGITS_FORMAT = "vahana-logits/1"
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX16 = re.compile(r"^[0-9a-f]{16}$")


# -------------------------------------------------------------------------------------- section 4: canonical JSON
def _str(s: str) -> str:
    out = ['"']
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch in "\b\f\n\r\t":
            out.append({"\b": "\\b", "\f": "\\f", "\n": "\\n", "\r": "\\r", "\t": "\\t"}[ch])
        elif o < 0x20 or o > 0x7E:
            if o > 0xFFFF:                           # UTF-16 surrogate pair
                o -= 0x10000
                out.append("\\u%04x\\u%04x" % (0xD800 + (o >> 10), 0xDC00 + (o & 0x3FF)))
            else:
                out.append("\\u%04x" % o)
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def canonical(v) -> str:
    """Canonical JSON (spec section 4)."""
    if v is None:
        return "null"
    if v is True:
        return "true"
    if v is False:
        return "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if v != v or v in (math.inf, -math.inf):
            raise ValueError("NaN and infinities have no JSON form")
        return repr(v)                               # shortest round-trip, '.0' kept, exponent form outside [1e-4, 1e16)
    if isinstance(v, str):
        return _str(v)
    if isinstance(v, (list, tuple)):
        return "[" + ",".join(canonical(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ",".join(_str(k) + ":" + canonical(v[k]) for k in sorted(v)) + "}"
    raise TypeError(f"not JSON: {type(v).__name__}")


def receipt_id(rec: dict) -> str:
    body = {k: v for k, v in rec.items() if k != "receipt_id"}
    return hashlib.sha256(canonical(body).encode("utf-8")).hexdigest()


# ------------------------------------------------------------------------------------------ section 2: the fields
def _ids(v) -> bool:
    return isinstance(v, list) and len(v) > 0 and all(type(t) is int and t >= 0 for t in v)


def _num(v) -> bool:
    return type(v) in (int, float)


def format_errors(rec) -> list[str]:
    """Everything wrong with the receipt's shape (empty when it is well formed)."""
    e = []
    if not isinstance(rec, dict):
        return ["not an object"]
    want = {"format", "model", "prompt_ids", "decoding", "output_ids", "logits", "produced_on", "receipt_id"}
    if set(rec) - want:
        e.append(f"unknown fields {sorted(set(rec) - want)}")
    if set(want) - set(rec):
        return e + [f"missing fields {sorted(want - set(rec))}"]
    if rec["format"] != FORMAT:
        e.append(f"format is {rec['format']!r}")
    m = rec["model"]
    if not isinstance(m, dict) or not isinstance(m.get("type"), str) or not m.get("type") or "fingerprint" not in m:
        e.append("model needs a type and a fingerprint (object or null)")
    elif m["fingerprint"] is not None:
        f = m["fingerprint"]
        if not isinstance(f, dict) or not isinstance(f.get("sha256"), str) or not _HEX64.match(f["sha256"]) \
                or f.get("mode") not in ("headers", "full"):
            e.append("fingerprint needs sha256 (64 hex) and mode (headers or full)")
    if not _ids(rec["prompt_ids"]):
        e.append("prompt_ids must be a non-empty list of token ids")
    if not _ids(rec["output_ids"]):
        e.append("output_ids must be a non-empty list of token ids")
    d = rec["decoding"]
    if not isinstance(d, dict):
        e.append("decoding must be an object")
    else:
        base = {"max_new_tokens", "eos_token_id", "sampler", "stop"}
        smp = {"temperature", "top_p", "seed"}
        if set(d) - base - smp:
            e.append(f"unknown decoding fields {sorted(set(d) - base - smp)}")
        n = d.get("max_new_tokens")
        if type(n) is not int or n < 1:
            e.append("max_new_tokens must be an integer >= 1")
        eos = d.get("eos_token_id", "missing")
        if not (eos is None or (type(eos) is int and eos >= 0) or (isinstance(eos, list) and all(
                type(t) is int and t >= 0 for t in eos))):
            e.append("eos_token_id must be null, a token id or a list of token ids")
        s = d.get("sampler")
        if s == "greedy":
            if smp & set(d):
                e.append("a greedy receipt has no temperature, top_p or seed")
        elif s == SAMPLER:
            if not smp <= set(d):
                e.append("the exact sampler needs temperature, top_p and seed")
            else:
                if not _num(d["temperature"]) or not d["temperature"] > 0:
                    e.append("temperature must be > 0")
                if not _num(d["top_p"]) or not 0 < d["top_p"] <= 1:
                    e.append("top_p must be in (0, 1]")
                if type(d["seed"]) is not int:
                    e.append("seed must be an integer")
        else:
            e.append(f"unknown sampler {s!r}")
        if "stop" in d and d["stop"] not in ("eos", "length", "client"):
            e.append(f"unknown stop {d['stop']!r}")
    lg = rec["logits"]
    if not isinstance(lg, dict) or set(lg) != {"dtype", "rows", "chain", "steps"}:
        e.append("logits needs exactly dtype, rows, chain and steps")
    else:
        if lg["dtype"] != "float32":
            e.append("logits dtype must be float32")
        if not isinstance(lg["chain"], str) or not _HEX64.match(lg["chain"]):
            e.append("logits chain must be 64 lowercase hex")
        if not isinstance(lg["steps"], list) or not all(isinstance(s, str) and _HEX16.match(s) for s in lg["steps"]):
            e.append("logits steps must be 16-hex strings")
        elif isinstance(rec["output_ids"], list) and not (
                lg["rows"] == len(lg["steps"]) == len(rec["output_ids"])):
            e.append("logits rows, steps and output_ids must have the same length")
    if not isinstance(rec["produced_on"], dict):
        e.append("produced_on must be an object")
    if not isinstance(rec["receipt_id"], str) or not _HEX64.match(rec["receipt_id"]):
        e.append("receipt_id must be 64 lowercase hex")
    return e


# ---------------------------------------------------------------------------------------------- section 8: stopping
def _eos(d) -> set:
    v = d.get("eos_token_id")
    return set(v) if isinstance(v, list) else ({v} if v is not None else set())


def stops_ok(rec: dict) -> bool:
    d, out = rec["decoding"], rec["output_ids"]
    eos, n = _eos(d), d["max_new_tokens"]
    if not 1 <= len(out) <= n or any(t in eos for t in out[:-1]):
        return False
    if d.get("stop") == "client":
        return out[-1] not in eos
    return out[-1] in eos or len(out) == n


# ---------------------------------------------------------------------------------- section 6: digests and chain
def row_digest(row) -> str:
    """SHA-256 of one step's logits: `row` is the 4*V little-endian float32 bytes, or a sequence of numbers."""
    b = row if isinstance(row, (bytes, bytearray)) else struct.pack("<%df" % len(row), *row)
    return hashlib.sha256(b).hexdigest()


def chain(digests) -> str:
    h = hashlib.sha256(b"vahana-logits-chain/1")
    for d in digests:
        h.update(bytes.fromhex(d))
    return h.hexdigest()


# ------------------------------------------------------------------------------------ section 7: choosing tokens
_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_INV_LN2 = 1.44269504088896338700e+00
_INV_FACT = [1.0 / float(math.factorial(n)) for n in range(13)]


def uniform(seed: int, step: int, row: int = 0) -> float:
    h = hashlib.sha256(f"{SAMPLER}|{int(seed)}|{int(step)}|{int(row)}".encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "little") >> 11) / 9007199254740992.0


def texp(z: float) -> float:
    if z < -745.0:
        return 0.0
    k = round(z * _INV_LN2)                          # Python's round is half to even
    r = (z - k * _LN2_HI) - k * _LN2_LO
    q = 1.0 / 6227020800.0
    for n in range(12, -1, -1):
        q = q * r + _INV_FACT[n]
    return math.ldexp(q, k)


def sample_row(logits, temperature: float, top_p: float, u: float) -> int:
    """One token from one row of float32 logits (as Python floats), by the spec's seven steps."""
    t = float(temperature)
    x = [float(v) / t for v in logits]
    m = max(x)
    p = [texp(v - m) for v in x]
    order = sorted(range(len(p)), key=lambda j: -p[j])    # stable: equal p keeps ascending id
    s = [p[j] for j in order]
    c, acc = [], 0.0
    for v in s:
        acc = v if not c else acc + v
        c.append(acc)
    if top_p < 1.0:
        lim = float(top_p) * c[-1]
        n = max(sum(1 for j in range(len(s)) if (c[j] - s[j]) < lim), 1)
    else:
        n = len(s)
    i = bisect.bisect_right(c, u * c[n - 1], 0, n)
    return order[min(i, n - 1)]


def greedy(logits) -> int:
    best, bi = None, 0
    for i, v in enumerate(logits):
        if best is None or v > best:
            best, bi = v, i
    return bi


# ------------------------------------------------------------------------------------------------- logits files
def load_logits(path_or_obj) -> list[bytes]:
    """A `vahana-logits/1` file -> one bytes object per step (4*V little-endian float32 bytes)."""
    o = path_or_obj
    if isinstance(o, str):
        with open(o, encoding="utf-8") as f:
            o = json.load(f)
    if o.get("format") != LOGITS_FORMAT or o.get("dtype") != "float32" or o.get("byteorder") != "little":
        raise ValueError("not a vahana-logits/1 float32 little-endian file")
    raw = base64.b64decode(o["data"])
    rows, vocab = int(o["rows"]), int(o["vocab"])
    if len(raw) != rows * vocab * 4:
        raise ValueError("logits data has the wrong size")
    return [raw[i * vocab * 4:(i + 1) * vocab * 4] for i in range(rows)]


def dump_logits(rows: list[bytes]) -> dict:
    vocab = len(rows[0]) // 4 if rows else 0
    return {"format": LOGITS_FORMAT, "dtype": "float32", "byteorder": "little", "rows": len(rows), "vocab": vocab,
            "data": base64.b64encode(b"".join(rows)).decode("ascii")}


# ------------------------------------------------------------------------------------------------- section 9: check
def check(rec, logits_rows=None) -> dict:
    """{"ok", "checks": {...}, "first_bad_step", "errors"}. `logits_rows`: one bytes (or number sequence) per step."""
    errs = format_errors(rec)
    checks = {"format": not errs}
    if errs:
        return {"ok": False, "checks": checks, "first_bad_step": None, "errors": errs}
    checks["intact"] = rec["receipt_id"] == receipt_id(rec)
    checks["stops"] = stops_ok(rec)
    checks["weights_named"] = rec["model"]["fingerprint"] is not None
    first = None
    if logits_rows is not None:
        out, d, want = rec["output_ids"], rec["decoding"], rec["logits"]["steps"]
        digs = [row_digest(r) for r in logits_rows]
        bad = next((i for i, (a, b) in enumerate(zip(digs, want)) if a[:16] != b), None)
        if bad is None and len(digs) != len(want):
            bad = min(len(digs), len(want))
        checks["logits"] = bad is None and chain(digs) == rec["logits"]["chain"]
        toks = []
        for i, r in enumerate(logits_rows):
            vals = list(struct.unpack("<%df" % (len(r) // 4), r)) if isinstance(r, (bytes, bytearray)) else \
                [struct.unpack("<f", struct.pack("<f", v))[0] for v in r]
            toks.append(greedy(vals) if d["sampler"] == "greedy" else
                        sample_row(vals, d["temperature"], d["top_p"], uniform(d["seed"], i, 0)))
        tok_bad = next((i for i, (a, b) in enumerate(zip(toks, out)) if a != b), None)
        if tok_bad is None and len(toks) != len(out):
            tok_bad = min(len(toks), len(out))
        checks["tokens"] = tok_bad is None
        first = min([x for x in (bad, tok_bad) if x is not None], default=None)
    ok = all(v for k, v in checks.items() if k != "weights_named")
    return {"ok": ok, "checks": checks, "first_bad_step": first, "errors": []}


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser("vahana check", description="Check a vahana-receipt/1 without the model "
                                 "(add --logits to also check the logits and tokens).")
    ap.add_argument("receipt")
    ap.add_argument("--logits", default=None, help="a vahana-logits/1 file with every step's logits")
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    a = ap.parse_args(argv)
    with open(a.receipt, encoding="utf-8") as f:
        rec = json.load(f)
    r = check(rec, load_logits(a.logits) if a.logits else None)
    if a.json:
        print(json.dumps(r, indent=1))
    else:
        print(f"vahana check: {'PASS' if r['ok'] else 'FAIL'}")
        for k, v in r["checks"].items():
            label = ("named" if v else "NOT NAMED (null fingerprint)") if k == "weights_named" else \
                ("ok" if v else "MISMATCH")
            print(f"  {k:13s} {label}")
        for e in r["errors"]:
            print("  error:", e)
        if r["first_bad_step"] is not None:
            print(f"  first wrong step: {r['first_bad_step']}")
        if "logits" not in r["checks"] and r["checks"].get("format"):
            print("  (logits and tokens not checked: pass --logits, or run `vahana verify --model` with the weights)")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
