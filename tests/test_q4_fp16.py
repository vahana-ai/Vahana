"""v1.4: twin-q4 records with fp16 group scales (dtype int8) run the same arithmetic as bf16-scale records (uint8).
When every scale is also a bf16 value, the two records hold the same weights, so every path must give the same bits:
the CPU expert kernel (one token: the fused path; several: the row path) and the GPU expert cache."""
import pytest
import torch

from vahana import q4
from vahana.experts import VahanaExperts
from vahana.modelspec import ExpertsSpec

E, H, I = 8, 256, 128


def _pair(r, c, g):
    """The same weights as bf16-scale (uint8) and fp16-scale (int8) records."""
    rb = q4.from_bf16((torch.randn(r, c, generator=g) * 0.05).to(torch.bfloat16), 32)
    nib, sc = rb[:, : c // 2], rb[:, c // 2:].contiguous().view(torch.bfloat16)
    s16 = sc.to(torch.float16)
    assert torch.equal(s16.to(torch.bfloat16), sc)                  # exact in fp16 at these magnitudes
    rh = torch.cat([nib, s16.contiguous().view(torch.uint8)], 1).contiguous().view(torch.int8)
    assert torch.equal(q4.dequant(rb, c), q4.dequant(rh, c))
    return rb, rh


def _experts(slot, recs):
    spec = ExpertsSpec(path=f"x{slot}", layer=slot, slot=slot, cls="test", layout="fused_concat", act="silu_glu",
                       E=E, I=I, H=H)
    return VahanaExperts(spec, weights=(*recs, None, None, None), nx=False)


def _models():
    g = torch.Generator().manual_seed(1)
    G = [_pair(I, H, g) for _ in range(E)]
    U = [_pair(I, H, g) for _ in range(E)]
    D = [_pair(H, I, g) for _ in range(E)]
    pick = lambda j: ([a[j] for a in G], [a[j] for a in U], [a[j] for a in D])
    return _experts(40, pick(0)), _experts(41, pick(1))


@pytest.mark.parametrize("n", [1, 3, 17])
def test_fp16_scale_records_same_bits_cpu(n):
    mb, mh = _models()
    assert mh.q4 and mh.g[0].dtype == torch.int8 and mb.g[0].dtype == torch.uint8
    g = torch.Generator().manual_seed(n)
    x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16)
    ti = torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(n)])
    tw = torch.softmax(torch.randn(n, 2, generator=g), -1)
    assert torch.equal(mb(x, ti, tw).view(torch.int16), mh(x, ti, tw).view(torch.int16))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no GPU")
@pytest.mark.parametrize("n", [1, 5])
def test_fp16_scale_records_same_bits_gpu_cache(n):
    from vahana.cache import gpu_slots_q4
    mb, mh = _models()
    dev = torch.device("cuda")
    st = lambda ws: torch.stack(ws).to(dev)
    g = torch.Generator().manual_seed(10 + n)
    x = (torch.randn(n, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    ti = torch.stack([torch.randperm(E, generator=g)[:2] for _ in range(n)]).to(dev)
    lut = torch.arange(E, device=dev)
    yb = gpu_slots_q4(x, ti, lut, st(mb.g), st(mb.u), st(mb.d), H, I)
    yh = gpu_slots_q4(x, ti, lut, st(mh.g), st(mh.u), st(mh.d), H, I)
    assert torch.equal(yb.view(torch.int16), yh.view(torch.int16))
