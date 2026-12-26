from pathlib import Path
import subprocess

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from precision_cliff.harness import run_sweep
from precision_cliff.numerics import (
    quantize_dequantize_e2m1_block16,
    quantize_dequantize_int4_block32,
)
from precision_cliff.regimes import (
    REGIME_SPECS,
    FallbackTracker,
    LoRAMuon,
    PrecisionLoRALinear,
    StrictFallbackError,
    _LoRABranchCompressedActFn,
    _native_fp8_scaled_mm,
    _newton_schulz5,
    _precompute_e2m1_block16_chunked,
    int4_saved_activations_context,
    make_optimizer,
    pack_int4_block32,
    prepack_frozen_fp8_weight,
    unpack_int4_block32,
)
from precision_cliff.schema import load_records


def test_prepack_frozen_fp8_weight_layouts_and_accuracy():
    torch.manual_seed(0)
    w = torch.randn(64, 128, dtype=torch.float32)

    if not hasattr(torch, "float8_e4m3fn"):
        pytest.skip("PyTorch build lacks float8_e4m3fn")

    for mode in ("rowwise", "tensorwise"):
        w_fwd, s_fwd, w_bwd, s_bwd = prepack_frozen_fp8_weight(w, scaling_mode=mode)
        assert w_fwd.dtype == torch.float8_e4m3fn
        assert w_bwd.dtype == torch.float8_e4m3fn
        assert w_fwd.shape == (64, 128) and w_fwd.is_contiguous()
        assert w_bwd.shape == (128, 64) and w_bwd.is_contiguous()
        # Transposed views must be column-major contiguous for torch._scaled_mm.
        assert w_fwd.t().stride() == (1, 128)
        assert w_bwd.t().stride() == (1, 64)
        if mode == "rowwise":
            assert s_fwd.shape == (1, 64) and s_fwd.dtype == torch.float32
            assert s_bwd.shape == (1, 128) and s_bwd.dtype == torch.float32
            deq_fwd = w_fwd.float() * s_fwd.t()
            deq_bwd = (w_bwd.float() * s_bwd.t()).t()
        else:
            assert s_fwd.ndim == 0 and s_fwd.dtype == torch.float32
            assert s_bwd.ndim == 0 and s_bwd.dtype == torch.float32
            deq_fwd = w_fwd.float() * s_fwd
            deq_bwd = (w_bwd.float() * s_bwd).t()

        rel_fwd = (w - deq_fwd).norm().item() / w.norm().item()
        rel_bwd = (w - deq_bwd).norm().item() / w.norm().item()
        assert rel_fwd < 0.04
        assert rel_bwd < 0.04


def test_precision_lora_caches_frozen_weights_and_releases_shadow(monkeypatch):
    torch.manual_seed(1)
    base = nn.Linear(64, 48, bias=False)

    layer_released = PrecisionLoRALinear(
        base,
        r=4,
        alpha=8.0,
        spec=REGIME_SPECS["fp8_frozen_base"],
        use_native_fp8=False,
        release_base_weight=True,
    )
    assert layer_released.weight is None
    assert layer_released.w_fwd is not None and layer_released.w_bwd is not None

    layer_kept = PrecisionLoRALinear(
        base,
        r=4,
        alpha=8.0,
        spec=REGIME_SPECS["fp8_frozen_base"],
        use_native_fp8=False,
        release_base_weight=False,
    )
    assert layer_kept.weight is not None

    # Ensure fp4_adjoint never calls quantize_dequantize_e2m1_block16 during forward/backward.
    layer_fp4 = PrecisionLoRALinear(
        base,
        r=4,
        alpha=8.0,
        spec=REGIME_SPECS["fp4_e2m1_adjoint"],
        use_native_fp8=False,
        release_base_weight=True,
    )
    assert layer_fp4.weight is None

    def _boom(*args, **kwargs):
        raise AssertionError("Frozen E2M1 weight must be cached at init, not recomputed per step")

    import precision_cliff.regimes as regimes_mod

    monkeypatch.setattr(regimes_mod, "quantize_dequantize_e2m1_block16", _boom)
    x = torch.randn(2, 16, 64, requires_grad=True)
    y = layer_fp4(x)
    y.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_chunked_e2m1_matches_full_exact():
    torch.manual_seed(2)
    w = torch.randn(1050, 64, dtype=torch.float32)
    ref = quantize_dequantize_e2m1_block16(w, block_size=16, frobenius_rescale=True)
    chunked = _precompute_e2m1_block16_chunked(w, block_size=16, frobenius_rescale=True, chunk_rows=256)
    torch.testing.assert_close(chunked, ref, rtol=1e-5, atol=1e-5)


def test_int4_block32_pack_unpack_storage_and_parity():
    torch.manual_seed(3)
    for shape in ((8, 64), (3, 17, 50)):
        x = torch.randn(shape, dtype=torch.float32)
        packed, scales = pack_int4_block32(x)
        assert packed.dtype == torch.uint8
        assert scales.dtype == torch.float16
        # Aligned shape should compress strictly to 0.5625 bytes/elem (3.56x vs BF16, 7.11x vs FP32).
        if x.numel() % 32 == 0:
            assert packed.nbytes + scales.nbytes == (x.numel() // 2) + (x.numel() // 32) * 2

        deq = unpack_int4_block32(packed, scales, x.shape, x.dtype)
        ref = quantize_dequantize_int4_block32(x, block_size=32)
        assert deq.shape == x.shape and deq.dtype == x.dtype
        rel_diff = (deq - ref).norm().item() / ref.norm().clamp(min=1e-6).item()
        assert rel_diff < 2e-3


def test_lora_compressed_act_preserves_exact_forward_and_compresses_backward():
    torch.manual_seed(4)
    x = torch.randn(2, 16, 64, requires_grad=True)
    lora_A = nn.Parameter(torch.randn(8, 64) * 0.1)
    lora_B = nn.Parameter(torch.randn(48, 8) * 0.1)
    scaling = 2.0

    # Exact reference forward.
    x_ref = x.detach().clone().requires_grad_(True)
    a_ref = nn.Parameter(lora_A.detach().clone())
    b_ref = nn.Parameter(lora_B.detach().clone())
    out_ref = F.linear(F.linear(x_ref, a_ref), b_ref) * scaling

    # Backward-only INT4 compressed LoRA branch.
    out_cmp = _LoRABranchCompressedActFn.apply(x, lora_A, lora_B, scaling)

    # Forward output must be exact (zero INT4 corruption on forward path).
    torch.testing.assert_close(out_cmp, out_ref, rtol=1e-6, atol=1e-6)

    grad_out = torch.randn_like(out_cmp)
    out_ref.backward(grad_out)
    out_cmp.backward(grad_out)

    # dB and dX must match exact autograd; dA uses dequantized INT4 x.
    torch.testing.assert_close(lora_B.grad, b_ref.grad, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=1e-5, atol=1e-5)

    x_deq = unpack_int4_block32(*pack_int4_block32(x.detach().reshape(-1, 64)), (32, 64), x.dtype)
    dh = (grad_out.reshape(-1, 48) * scaling) @ lora_B.detach()
    expected_dA = dh.t() @ x_deq
    torch.testing.assert_close(lora_A.grad, expected_dA, rtol=1e-5, atol=1e-5)

    # Verify dA cosine similarity vs exact FP32 is high yet reflects real INT4 compression noise.
    cos = F.cosine_similarity(lora_A.grad.reshape(-1), a_ref.grad.reshape(-1), dim=0).item()
    assert 0.98 < cos < 1.0


def test_int4_saved_activations_context_zero_forward_corruption():
    torch.manual_seed(5)

    class _MiniMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate = nn.Linear(128, 256, bias=False)
            self.up = nn.Linear(128, 256, bias=False)
            self.down = nn.Linear(256, 128, bias=False)

        def forward(self, x):
            return self.down(F.silu(self.gate(x)) * self.up(x))

    mlp = _MiniMLP()
    x1 = torch.randn(2, 16, 128, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 16, 128)

    y1 = mlp(x1)
    y1.backward(grad_out)
    g_gate_ref = mlp.gate.weight.grad.clone()
    mlp.zero_grad(set_to_none=True)

    with int4_saved_activations_context(mlp, enabled=True, working_dtype=torch.float32):
        y2 = mlp(x2)
    # Forward pass must be bit-identical!
    torch.testing.assert_close(y2, y1, rtol=0.0, atol=0.0)
    y2.backward(grad_out)
    cos = F.cosine_similarity(mlp.gate.weight.grad.reshape(-1), g_gate_ref.reshape(-1), dim=0).item()
    assert 0.99 < cos < 1.0


def test_fp8_base_act_int4_step1_loss_matches_fp8_frozen_base(tmp_path: Path):
    out = tmp_path / "parity.jsonl"
    run_sweep(
        model_id="tiny",
        regimes=["bf16_eager", "fp8_frozen_base", "fp8_base_act_int4"],
        seq_lens=[32],
        batch_sizes=[2],
        lora_r=4,
        lora_alpha=8.0,
        warmup_steps=1,
        measure_steps=3,
        repeats=1,
        seed=77,
        out_path=out,
        resume=False,
        device_str="cpu",
    )
    recs = {r.regime: r for r in load_records(out)}
    # Step-1 forward pass has zero INT4 activation corruption, so step1_loss matches fp8_frozen_base.
    assert recs["fp8_base_act_int4"].step1_loss == pytest.approx(recs["fp8_frozen_base"].step1_loss, abs=1e-6)


def test_strict_fallback_catches_unaligned_native_fp8():
    a = torch.randn(17, 17)
    w = torch.randn(17, 17)
    scale = torch.tensor(1.0)

    strict_tracker = FallbackTracker(strict=True)
    with pytest.raises(StrictFallbackError):
        _native_fp8_scaled_mm(
            a,
            w,
            scale,
            scaling_mode="tensorwise",
            fast_accum=True,
            out_dtype=torch.float32,
            tracker=strict_tracker,
            stage="forward",
        )

    soft_tracker = FallbackTracker(strict=False)
    res = _native_fp8_scaled_mm(
        a,
        w,
        scale,
        scaling_mode="tensorwise",
        fast_accum=True,
        out_dtype=torch.float32,
        tracker=soft_tracker,
        stage="forward",
    )
    assert res is None
    assert len(soft_tracker.events) == 1
    assert soft_tracker.events[0]["kind"] == "fp8_scaled_mm_fallback"
    assert soft_tracker.events[0]["expected"] == "false"


def test_muon_optimizer_orthogonalization_and_sweep(tmp_path: Path):
    torch.manual_seed(6)
    g = torch.randn(8, 64)
    orth = _newton_schulz5(g, steps=5)
    assert orth.shape == g.shape
    gram = orth @ orth.t()
    # Singular values should cluster near 1.0 (off-diagonals small, diagonals ~1).
    diag = torch.diag(gram)
    assert torch.all((diag > 0.7) & (diag < 1.3))

    # Zero grad (as on lora_A at step 0) must stay finite zeros.
    zeros = _newton_schulz5(torch.zeros(8, 64), steps=5)
    assert torch.isfinite(zeros).all() and zeros.abs().max().item() == 0.0

    tracker = FallbackTracker(strict=True)
    opt = make_optimizer(
        [nn.Parameter(torch.randn(8, 32))],
        lr=1e-4,
        use_fused=False,
        device=torch.device("cpu"),
        tracker=tracker,
        optimizer_name="muon",
    )
    assert isinstance(opt, LoRAMuon)

    out = tmp_path / "muon.jsonl"
    recs = run_sweep(
        model_id="tiny",
        regimes=["bf16_eager", "bf16_chunked_ce", "fp8_frozen_base"],
        seq_lens=[32],
        batch_sizes=[2],
        lora_r=4,
        lora_alpha=8.0,
        warmup_steps=1,
        measure_steps=3,
        repeats=1,
        seed=11,
        out_path=out,
        resume=False,
        device_str="cpu",
        optimizer_name="muon",
    )
    assert len(recs) == 3
    assert all(r.notes.get("optimizer") == "muon" for r in recs)


def test_run_colab_script_cli_validation():
    repo_root = Path(__file__).resolve().parents[1]
    script = repo_root / "scripts" / "run_colab.sh"

    syntax = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert syntax.returncode == 0, syntax.stderr

    help_res = subprocess.run(["bash", str(script), "--help"], capture_output=True, text=True)
    assert help_res.returncode == 0
    assert "--gpu H100|A100|G4|L4" in help_res.stdout
    assert "--optimizer adamw|muon" in help_res.stdout

    bad_gpu = subprocess.run(["bash", str(script), "--gpu", "INVALID"], capture_output=True, text=True)
    assert bad_gpu.returncode == 2
    assert "Unsupported --gpu" in bad_gpu.stderr


def test_frozen_chunked_ce_matches_full_ce_with_ignore_index():
    from precision_cliff.regimes import chunked_linear_cross_entropy

    torch.manual_seed(9)
    h1 = torch.randn(2, 19, 64, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w = torch.randn(128, 64)  # frozen (requires_grad=False)
    y = torch.randint(0, 128, (2, 19))
    y[:, -4:] = -100  # masked padding tokens

    loss_chunked = chunked_linear_cross_entropy(h1, w, y, chunk_rows=7, ignore_index=-100)
    loss_chunked.backward()

    logits_ref = F.linear(h2[:, :-1, :], w).float()
    loss_ref = F.cross_entropy(logits_ref.reshape(-1, 128), y[:, 1:].reshape(-1), ignore_index=-100)
    loss_ref.backward()

    torch.testing.assert_close(loss_chunked, loss_ref, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(h1.grad, h2.grad, rtol=1e-5, atol=1e-5)
    # Also verify all-ignored labels return exact 0 loss and 0 grad without NaN.
    h3 = torch.randn(1, 5, 64, requires_grad=True)
    y_all_ign = torch.full((1, 5), -100, dtype=torch.long)
    l0 = chunked_linear_cross_entropy(h3, w, y_all_ign, chunk_rows=2, ignore_index=-100)
    l0.backward()
    assert l0.item() == 0.0 and torch.isfinite(h3.grad).all() and h3.grad.abs().max().item() == 0.0
