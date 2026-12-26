import pytest
import torch

from precision_cliff.numerics import (
    batch_digest_sha256,
    compare_grad_snapshots,
    quantize_dequantize_e2m1_block16,
    quantize_dequantize_fp8_e4m3_rowwise,
    quantize_dequantize_int4_block32,
)
from precision_cliff.regimes import FallbackTracker, StrictFallbackError


def test_batch_digest_is_deterministic():
    b1 = [(torch.arange(16).view(2, 8), torch.arange(16).view(2, 8))]
    b2 = [(torch.arange(16).view(2, 8), torch.arange(16).view(2, 8))]
    b3 = [(torch.arange(16).view(2, 8) + 1, torch.arange(16).view(2, 8))]
    assert batch_digest_sha256(b1) == batch_digest_sha256(b2)
    assert batch_digest_sha256(b1) != batch_digest_sha256(b3)


def test_quantizers_preserve_shape_and_accuracy_ordering():
    torch.manual_seed(0)
    x = torch.randn(32, 64)
    q_fp8 = quantize_dequantize_fp8_e4m3_rowwise(x)
    q_int4 = quantize_dequantize_int4_block32(x)
    q_e2m1 = quantize_dequantize_e2m1_block16(x)

    assert q_fp8.shape == x.shape
    assert q_int4.shape == x.shape
    assert q_e2m1.shape == x.shape

    err_fp8 = (x - q_fp8).norm().item() / x.norm().item()
    err_int4 = (x - q_int4).norm().item() / x.norm().item()
    err_e2m1 = (x - q_e2m1).norm().item() / x.norm().item()

    assert err_fp8 < 0.05
    assert err_fp8 < err_int4
    assert err_fp8 < err_e2m1


def test_grad_cosine_catches_rotation():
    ref = {"layer.lora_A": torch.tensor([1.0, 0.0, 0.0, 0.0])}
    same = {"layer.lora_A": torch.tensor([1.0, 0.0, 0.0, 0.0])}
    ortho = {"layer.lora_A": torch.tensor([0.0, 1.0, 0.0, 0.0])}
    assert compare_grad_snapshots(same, ref)["grad_cosine_sim_min"] == pytest.approx(1.0)
    assert compare_grad_snapshots(ortho, ref)["grad_cosine_sim_min"] == pytest.approx(0.0)


def test_strict_fallback_raises_on_unexpected():
    t = FallbackTracker(strict=True)
    t.record("expected_emulation", "ok", expected=True)
    assert len(t.events) == 1
    with pytest.raises(StrictFallbackError):
        t.record("unexpected_failure", "boom", expected=False)
