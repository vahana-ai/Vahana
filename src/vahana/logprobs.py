"""D8: exact logprobs (the same bits on every machine) and teacher-forced scoring.

log_softmax: from the step's fp32 logits, in binary64, with IEEE basic operations only (+, -, *, /, exact exponent
extraction) and a fixed summation order, so a logprob is the same number on every CPU, GPU, numpy and OS:

    x = float64(logit) [/ temperature]       m = max(x)        z = x - m
    S = texp(z[0]) + texp(z[1]) + ...  (strictly left to right; texp: the exact sampler's exp)
    logprob = z - tlog(S)                    (tlog: fdlibm's log algorithm, < 1 ulp)

`raw_logprobs` is the model's own distribution; `processed_logprobs` divides by the sampling temperature first (the
nucleus cut is not applied). Top-k lists are ordered by logprob, ties by token id.

score(): the logprobs these weights give to a completion after a prompt, equal bit for bit to the logprobs at
generation time (solo or inside a continuous batch). Attention models use one teacher-forced pass (bit-identical to
decode in Vahana); models with recurrent / linear-attention layers re-run the decode with the completion's tokens
forced, because their chunked prefill computes different bits from their step-by-step decode.
"""
from __future__ import annotations

import numpy as np

from .receipt import texp

_LN2_HI = 6.93147180369123816490e-01
_LN2_LO = 1.90821492927058770002e-10
_LG = (6.666666666666735130e-01, 3.999999999940941908e-01, 2.857142874366239149e-01, 2.222219843214978396e-01,
       1.818357216161805012e-01, 1.531383769920937332e-01, 1.479819860511658591e-01)
_SQRT_HALF = 0.70710678118654752440
MODES = ("raw_logprobs", "processed_logprobs")


def tlog(x):
    """log(x) for finite x > 0 in binary64 with IEEE basic operations only (fdlibm e_log.c's algorithm)."""
    x = np.asarray(x, dtype=np.float64)
    m, e = np.frexp(x)                               # x = m * 2^e, m in [0.5, 1): exact
    small = m < _SQRT_HALF
    m = np.where(small, m * 2.0, m)                  # 1 + f in [sqrt(1/2), sqrt(2))
    k = np.where(small, e - 1, e).astype(np.float64)
    f = m - 1.0                                      # exact (Sterbenz)
    s = f / (2.0 + f)
    z = s * s
    w = z * z
    t1 = w * (_LG[1] + w * (_LG[3] + w * _LG[5]))
    t2 = z * (_LG[0] + w * (_LG[2] + w * (_LG[4] + w * _LG[6])))
    r = t2 + t1
    hfsq = 0.5 * f * f
    return k * _LN2_HI - ((hfsq - (s * (hfsq + r) + k * _LN2_LO)) - f)


def log_softmax(row, temperature: float | None = None) -> np.ndarray:
    """One row of fp32 logits -> binary64 logprobs (see the module docstring)."""
    x = np.asarray(row, dtype=np.float32).astype(np.float64)
    if temperature is not None and temperature != 1.0:
        x = x / float(temperature)
    z = x - x.max()
    s = np.add.accumulate(texp(z))[-1]               # strictly sequential
    return z - tlog(s)


def top(lp: np.ndarray, k: int) -> list[tuple[int, float]]:
    """The k largest logprobs as (token id, logprob), ties by ascending token id (independent of the sort used)."""
    if k <= 0:
        return []
    k = min(k, lp.shape[0])
    th = np.partition(lp, lp.shape[0] - k)[lp.shape[0] - k]
    cand = np.nonzero(lp >= th)[0]                   # ascending ids
    cand = cand[np.argsort(-lp[cand], kind="stable")][:k]
    return [(int(i), float(lp[i])) for i in cand]


def rows(logits, tokens, k: int = 0, mode: str = "raw_logprobs", temperature: float | None = None):
    """Per step: (logprob of tokens[i], top-k list). logits: [n, V] (torch or numpy), one row per token."""
    if mode not in MODES:
        raise ValueError(f"logprobs_mode must be one of {MODES}")
    import torch
    a = logits.detach().float().cpu().numpy() if isinstance(logits, torch.Tensor) else np.asarray(logits, np.float32)
    a = a.reshape(-1, a.shape[-1])
    t = temperature if mode == "processed_logprobs" else None
    out = []
    for i, tok in enumerate(tokens):
        lp = log_softmax(a[i], t)
        out.append((float(lp[int(tok)]), top(lp, k)))
    return out


def logits_for(model, prompt_ids, completion_ids):
    """fp32 logits [len(completion), V] these weights give at each completion step (generation-time bits)."""
    import torch

    from . import decode
    from .experts import ensure_model
    from .receipt import _attention_only
    ensure_model(model)
    dev = getattr(model, "_vahana_device", None) or next(model.parameters()).device
    p = [int(t) for t in prompt_ids]
    c = [int(t) for t in completion_ids]
    if not c:
        return torch.zeros(0, model.config.get_text_config().vocab_size)
    if _attention_only(model):                       # one pass: bit-identical to the decode's logits
        full = torch.tensor([p + c[:-1]], dtype=torch.long, device=dev)
        with torch.no_grad():
            return model(full, use_cache=False, logits_to_keep=len(c)).logits[0].float().cpu()
    forced = iter(c)                                 # recurrent layers: replay the decode with these tokens

    def sampler(lg):
        return torch.tensor([[next(forced)]], dtype=torch.long)
    r = decode.generate(model, torch.tensor([p], dtype=torch.long, device=dev), max_new_tokens=len(c),
                        return_logits=True, sampler=sampler, graph=dev.type == "cuda")
    return r["logits"].reshape(-1, r["logits"].shape[-1]).float().cpu()


def prompt_logits(model, prompt_ids, keep_last: bool = False):
    """fp32 logits [len(prompt) - 1, V]: row j predicts prompt[j + 1] (one prefill pass over the prompt). keep_last
    also returns the last row (the next token's logits): then [len(prompt), V]."""
    import torch
    from .experts import ensure_model
    ensure_model(model)
    dev = getattr(model, "_vahana_device", None) or next(model.parameters()).device
    p = [int(t) for t in prompt_ids]
    if len(p) < (1 if keep_last else 2):
        return torch.zeros(0, model.config.get_text_config().vocab_size)
    with torch.no_grad():
        lg = model(torch.tensor([p], dtype=torch.long, device=dev), use_cache=False).logits[0]
    return (lg if keep_last else lg[:-1]).float().cpu()


def score(model, prompt_ids, completion_ids, k: int = 0, mode: str = "raw_logprobs",
          temperature: float | None = None):
    """[(logprob of completion[i], top-k)] equal bit for bit to what generation returned for these tokens."""
    return rows(logits_for(model, prompt_ids, completion_ids), completion_ids, k, mode, temperature)
