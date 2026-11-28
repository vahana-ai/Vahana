"""v1.4: a 4-bit non-expert linear on the CPU gives the bits of its bf16 expansion (1.3's weight bf16(q * s))."""
import pytest
import torch

from vahana import q4, q4lin
from vahana.q4lin import Q4Linear, _bf16_weight
from vahana.runtime import cpu_linear


@pytest.mark.parametrize("K,R,G", [(2048, 512, 128), (4096, 2048, 128), (768, 64, 32), (2048, 4096, 64)])
@pytest.mark.parametrize("n", [1, 3, 16, 21])
@pytest.mark.parametrize("sdt,mag", [(torch.bfloat16, 0.05), (torch.float16, 0.05), (torch.float16, 2e-6)])
def test_cpu_q4_linear_bits(K, R, G, n, sdt, mag):
    """bf16 scales, fp16 scales, and fp16 scales small enough to be subnormal (the fp16 -> fp32 conversion's hard case)."""
    g = torch.Generator().manual_seed(K + R + n)
    W = (torch.randn(R, K, generator=g) * mag).to(torch.bfloat16)
    rec = q4.from_bf16(W, G, scale_dtype=sdt)
    assert rec.dtype == (torch.int8 if sdt == torch.float16 else torch.uint8)
    x = (torch.randn(n, K, generator=g) * 2).to(torch.bfloat16)
    ref = cpu_linear(_bf16_weight(rec, K).contiguous(), x)            # 1.3: expand once, bf16 twin linear
    got = Q4Linear(rec, K, R)(x)
    assert got.dtype == torch.bfloat16 and got.shape == (n, R)
    assert torch.equal(got.view(torch.int16), ref.view(torch.int16))


def test_supported_cpu_rows_in_fours():
    assert q4lin.supported(2048, 4, "cpu") and not q4lin.supported(2048, 6, "cpu") and q4lin.supported(2048, 6)
