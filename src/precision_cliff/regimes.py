"""Precision regime builders, custom autograd low-precision LoRA layers, and strict fallback guard."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from precision_cliff.numerics import (
    quantize_dequantize_e2m1_block16,
    quantize_dequantize_fp8_e4m3_rowwise,
)

ALL_REGIMES = (
    "bf16_eager",
    "bf16_compiled",
    "bf16_chunked_ce",
    "fp8_frozen_base",
    "fp8_base_act_int4",
    "fp4_e2m1_adjoint",
)

_FP8_E4M3_MAX = 448.0
_INT4_BLOCK_SIZE = 32
_INT4_PACK_TAG = "_pcb_int4_b32"

# Per-CUDA-device cached capability probes:
#   device_index -> (scaling_mode: "rowwise"|"tensorwise"|None, use_fast_accum: bool|None)
_FP8_CONFIG_CACHE: dict[int, tuple[str | None, bool | None]] = {}
_TRITON_FP8_OK: dict[int, bool] = {}
_TRITON_INT4_OK: dict[int, bool] = {}
_LIGER_FLCE_CACHE: dict[int, nn.Module] = {}

try:
    import triton  # type: ignore
    import triton.language as tl  # type: ignore

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore
    tl = None  # type: ignore
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _triton_quantize_fp8_rowwise_kernel(
        x_ptr,
        out_ptr,
        scale_ptr,
        n_cols,
        stride_x,
        stride_out,
        BLOCK_K: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        row_max = 0.0
        for k_start in range(0, n_cols, BLOCK_K):
            offs = k_start + tl.arange(0, BLOCK_K)
            mask = offs < n_cols
            vals = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=0))
        scale = tl.maximum(row_max, 1e-12) / 448.0
        tl.store(scale_ptr + row, scale)
        inv_scale = 1.0 / scale
        for k_start in range(0, n_cols, BLOCK_K):
            offs = k_start + tl.arange(0, BLOCK_K)
            mask = offs < n_cols
            vals = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
            clamped = tl.minimum(tl.maximum(vals * inv_scale, -448.0), 448.0)
            tl.store(out_ptr + row * stride_out + offs, clamped.to(tl.float8e4nv), mask=mask)

    @triton.jit
    def _triton_pack_int4_block32_kernel(
        x_ptr,
        packed_ptr,
        scale_ptr,
        n_groups,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < n_groups
        p_offs = tl.arange(0, 16)
        mask_2d = g_mask[:, None]

        even_idx = g_offs[:, None] * 32 + p_offs[None, :] * 2
        odd_idx = even_idx + 1
        v_even = tl.load(x_ptr + even_idx, mask=mask_2d, other=0.0).to(tl.float32)
        v_odd = tl.load(x_ptr + odd_idx, mask=mask_2d, other=0.0).to(tl.float32)

        amax = tl.maximum(tl.max(tl.abs(v_even), axis=1), tl.max(tl.abs(v_odd), axis=1))
        scale = tl.maximum(amax, 1e-12) / 7.0
        inv_scale = 1.0 / scale[:, None]

        se = v_even * inv_scale
        so = v_odd * inv_scale
        qe = tl.where(se >= 0.0, tl.floor(se + 0.5), -tl.floor(-se + 0.5))
        qo = tl.where(so >= 0.0, tl.floor(so + 0.5), -tl.floor(-so + 0.5))
        qe = tl.minimum(tl.maximum(qe, -7.0), 7.0)
        qo = tl.minimum(tl.maximum(qo, -7.0), 7.0)

        ue = (qe + 8.0).to(tl.uint8)
        uo = (qo + 8.0).to(tl.uint8)
        packed = ue | (uo << 4)

        pack_idx = g_offs[:, None] * 16 + p_offs[None, :]
        tl.store(packed_ptr + pack_idx, packed, mask=mask_2d)
        tl.store(scale_ptr + g_offs, tl.maximum(scale, 1e-7).to(tl.float16), mask=g_mask)

    @triton.jit
    def _triton_unpack_int4_block32_kernel(
        packed_ptr,
        scale_ptr,
        out_ptr,
        n_groups,
        BLOCK_GROUPS: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        g_offs = pid * BLOCK_GROUPS + tl.arange(0, BLOCK_GROUPS)
        g_mask = g_offs < n_groups
        p_offs = tl.arange(0, 16)
        mask_2d = g_mask[:, None]

        pack_idx = g_offs[:, None] * 16 + p_offs[None, :]
        packed = tl.load(packed_ptr + pack_idx, mask=mask_2d, other=0)
        scale = tl.load(scale_ptr + g_offs, mask=g_mask, other=0.0).to(tl.float32)[:, None]

        qe = ((packed & 0x0F).to(tl.int32) - 8).to(tl.float32) * scale
        qo = (((packed >> 4) & 0x0F).to(tl.int32) - 8).to(tl.float32) * scale

        even_idx = g_offs[:, None] * 32 + p_offs[None, :] * 2
        odd_idx = even_idx + 1
        tl.store(out_ptr + even_idx, qe.to(out_ptr.dtype.element_ty), mask=mask_2d)
        tl.store(out_ptr + odd_idx, qo.to(out_ptr.dtype.element_ty), mask=mask_2d)


class StrictFallbackError(RuntimeError):
    """Raised when PRECISION_CLIFF_STRICT_FALLBACK=1 and a native kernel degrades."""


class FallbackTracker:
    def __init__(self, strict: bool | None = None) -> None:
        if strict is None:
            strict = os.environ.get("PRECISION_CLIFF_STRICT_FALLBACK", "1") != "0"
        self.strict = strict
        self.events: list[dict[str, str]] = []
        self._seen: set[tuple[str, str]] = set()

    def record(self, kind: str, reason: str, expected: bool = True) -> None:
        if self.strict and not expected:
            raise StrictFallbackError(f"[{kind}] {reason}")
        key = (kind, reason)
        if key not in self._seen:
            self._seen.add(key)
            self.events.append({"kind": kind, "reason": reason, "expected": str(expected).lower()})


@dataclass(frozen=True)
class RegimeSpec:
    name: str
    weight_mode: str  # "bf16" | "fp8" | "fp4_adjoint"
    act_compress: str  # "none" | "int4_block32"
    use_chunked_ce: bool
    use_compile: bool
    use_fused_adamw: bool


REGIME_SPECS: dict[str, RegimeSpec] = {
    "bf16_eager": RegimeSpec("bf16_eager", "bf16", "none", False, False, False),
    "bf16_compiled": RegimeSpec("bf16_compiled", "bf16", "none", False, True, True),
    "bf16_chunked_ce": RegimeSpec("bf16_chunked_ce", "bf16", "none", True, False, True),
    "fp8_frozen_base": RegimeSpec("fp8_frozen_base", "fp8", "none", True, False, True),
    "fp8_base_act_int4": RegimeSpec("fp8_base_act_int4", "fp8", "int4_block32", True, False, True),
    "fp4_e2m1_adjoint": RegimeSpec("fp4_e2m1_adjoint", "fp4_adjoint", "int4_block32", True, False, True),
}


def _probe_scaled_mm(device: torch.device, *, rowwise: bool, fast_accum: bool | None) -> bool:
    try:
        a = torch.ones((16, 16), device=device, dtype=torch.float8_e4m3fn)
        b = torch.ones((16, 16), device=device, dtype=torch.float8_e4m3fn).t()
        if rowwise:
            sa = torch.ones((16, 1), device=device, dtype=torch.float32)
            sb = torch.ones((1, 16), device=device, dtype=torch.float32)
        else:
            sa = torch.ones((), device=device, dtype=torch.float32)
            sb = torch.ones((), device=device, dtype=torch.float32)
        kwargs: dict[str, object] = {"scale_a": sa, "scale_b": sb, "out_dtype": torch.bfloat16}
        if fast_accum is not None:
            kwargs["use_fast_accum"] = fast_accum
        out = torch._scaled_mm(a, b, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        return bool(out.shape == (16, 16) and out.dtype == torch.bfloat16 and torch.isfinite(out).all().item())
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError):
        return False


def _probe_triton_fp8_quant(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _TRITON_FP8_OK:
        return _TRITON_FP8_OK[idx]
    try:
        x = torch.randn((16, 64), device=device, dtype=torch.bfloat16)
        q_tri, s_tri = _triton_quantize_fp8_rowwise(x)
        q_ref, s_ref = _torch_quantize_fp8_rowwise(x)
        deq_tri = q_tri.float() * s_tri
        deq_ref = q_ref.float() * s_ref
        scale_diff = float((s_tri - s_ref).abs().max().item())
        rel_err = float(((deq_tri - deq_ref).norm() / deq_ref.norm().clamp(min=1e-6)).item())
        ok = bool(
            q_tri.shape == x.shape
            and q_tri.dtype == torch.float8_e4m3fn
            and torch.isfinite(deq_tri).all().item()
            and scale_diff < 1e-4
            and rel_err < 0.02
        )
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError, ValueError):
        ok = False
    _TRITON_FP8_OK[idx] = ok
    return ok


def _probe_triton_int4(device: torch.device) -> bool:
    if not _HAS_TRITON or device.type != "cuda":
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _TRITON_INT4_OK:
        return _TRITON_INT4_OK[idx]
    try:
        x = torch.randn((4, 64), device=device, dtype=torch.bfloat16)
        p_tri, s_tri = _triton_pack_int4_block32(x)
        u_tri = _triton_unpack_int4_block32(p_tri, s_tri, x.shape, x.dtype)
        p_ref, s_ref = _torch_pack_int4_block32(x)
        u_ref = _torch_unpack_int4_block32(p_ref, s_ref, x.shape, x.dtype)
        rel_err = float(((u_tri.float() - u_ref.float()).norm() / x.float().norm().clamp(min=1e-6)).item())
        ok = bool(u_tri.shape == x.shape and u_tri.dtype == x.dtype and rel_err < 2e-2)
    except (RuntimeError, TypeError, ValueError):
        ok = False
    _TRITON_INT4_OK[idx] = ok
    return ok


def detect_native_fp8_config(device: torch.device) -> tuple[str | None, bool | None]:
    """One-time cached probe for SM89+ torch._scaled_mm scaling mode ('rowwise'|'tensorwise'|None)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx in _FP8_CONFIG_CACHE:
        return _FP8_CONFIG_CACHE[idx]

    major, minor = torch.cuda.get_device_capability(device)
    if (major, minor) < (8, 9) or not hasattr(torch, "_scaled_mm") or not hasattr(torch, "float8_e4m3fn"):
        _FP8_CONFIG_CACHE[idx] = (None, None)
        return None, None

    candidates = (
        ("rowwise", True),
        ("rowwise", False),
        ("rowwise", None),
        ("tensorwise", True),
        ("tensorwise", False),
        ("tensorwise", None),
    )
    for mode, fast_accum in candidates:
        if _probe_scaled_mm(device, rowwise=(mode == "rowwise"), fast_accum=fast_accum):
            _FP8_CONFIG_CACHE[idx] = (mode, fast_accum)
            if mode == "rowwise":
                _probe_triton_fp8_quant(device)
            return mode, fast_accum

    _FP8_CONFIG_CACHE[idx] = (None, None)
    return None, None


def device_supports_native_fp8(device: torch.device) -> bool:
    return detect_native_fp8_config(device)[0] is not None


def _torch_quantize_fp8_rowwise(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = x_2d.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).contiguous()
    qx = (x_2d.float() * (_FP8_E4M3_MAX / amax)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return qx.contiguous(), scale


def _triton_quantize_fp8_rowwise(x_2d: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_c = x_2d.contiguous()
    m, k = x_c.shape
    out = torch.empty((m, k), device=x_c.device, dtype=torch.float8_e4m3fn)
    scales = torch.empty((m, 1), device=x_c.device, dtype=torch.float32)
    block_k = 1024 if k >= 1024 else triton.next_power_of_2(max(k, 16))
    _triton_quantize_fp8_rowwise_kernel[(m,)](
        x_c,
        out,
        scales,
        k,
        x_c.stride(0),
        out.stride(0),
        BLOCK_K=block_k,
        num_warps=4,
    )
    return out, scales


def quantize_fp8_dynamic(
    x_2d: torch.Tensor,
    *,
    scaling_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dynamically quantize 2D activation/grad tensor to float8_e4m3fn + float32 scale."""
    if scaling_mode == "rowwise":
        if x_2d.is_cuda:
            idx = x_2d.device.index if x_2d.device.index is not None else torch.cuda.current_device()
            if _TRITON_FP8_OK.get(idx, False):
                return _triton_quantize_fp8_rowwise(x_2d)
        return _torch_quantize_fp8_rowwise(x_2d)
    amax = x_2d.abs().amax().float().clamp(min=1e-12)
    scale = amax / _FP8_E4M3_MAX
    qx = (x_2d.float() * (_FP8_E4M3_MAX / amax)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return qx.contiguous(), scale


def prepack_frozen_fp8_weight(
    weight: torch.Tensor,
    *,
    scaling_mode: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pre-quantize & layout-pack frozen weight W (N, K) once for native _scaled_mm fwd & bwd.

    Returns:
      w_fwd_fp8: (N, K) row-major float8_e4m3fn (so w_fwd_fp8.t() is (K, N) col-major for fwd)
      w_fwd_scale: (1, N) float32 (rowwise) or scalar float32 (tensorwise)
      w_bwd_fp8: (K, N) row-major float8_e4m3fn (so w_bwd_fp8.t() is (N, K) col-major for bwd dX)
      w_bwd_scale: (1, K) float32 (rowwise) or scalar float32 (tensorwise)
    """
    w_f = weight.detach().float()
    if scaling_mode == "rowwise":
        amax_fwd = w_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        s_fwd = amax_fwd / _FP8_E4M3_MAX
        w_fwd_fp8 = (w_f / s_fwd).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        w_fwd_scale = s_fwd.t().contiguous().to(torch.float32)  # (1, N)

        wt_f = w_f.t().contiguous()  # (K, N)
        amax_bwd = wt_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
        s_bwd = amax_bwd / _FP8_E4M3_MAX
        w_bwd_fp8 = (wt_f / s_bwd).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
        w_bwd_scale = s_bwd.t().contiguous().to(torch.float32)  # (1, K)
        return w_fwd_fp8, w_fwd_scale, w_bwd_fp8, w_bwd_scale

    amax = w_f.abs().amax().clamp(min=1e-12)
    scale = (amax / _FP8_E4M3_MAX).to(torch.float32)
    w_fwd_fp8 = (w_f / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).contiguous()
    w_bwd_fp8 = w_fwd_fp8.t().contiguous()
    return w_fwd_fp8, scale, w_bwd_fp8, scale.clone()


def _precompute_e2m1_block16_chunked(
    weight: torch.Tensor,
    *,
    block_size: int = 16,
    frobenius_rescale: bool = True,
    chunk_rows: int = 512,
) -> torch.Tensor:
    """Memory-bounded exact E2M1 1x16 block-scaled weight adjoint precomputation."""
    n_rows, n_cols = weight.shape
    if n_cols % block_size != 0 or n_rows <= chunk_rows:
        return quantize_dequantize_e2m1_block16(
            weight.detach(), block_size=block_size, frobenius_rescale=frobenius_rescale
        ).contiguous()

    out = torch.empty_like(weight, dtype=torch.float32)
    orig_sq = 0.0
    deq_sq = 0.0
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        chunk = weight.detach()[start:end]
        deq_chunk = quantize_dequantize_e2m1_block16(
            chunk, block_size=block_size, frobenius_rescale=False
        ).float()
        out[start:end] = deq_chunk
        if frobenius_rescale:
            orig_sq += float(chunk.float().pow(2).sum().item())
            deq_sq += float(deq_chunk.pow(2).sum().item())

    if frobenius_rescale:
        ratio = max(0.95, min(1.10, (orig_sq**0.5) / max(deq_sq**0.5, 1e-12)))
        out.mul_(ratio)
    return out.to(weight.dtype).contiguous()


def _dequantize_packed_fp8_weight(
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    scale = w_scale.t() if w_scale.ndim == 2 else w_scale
    return (w_fp8.float() * scale).to(out_dtype)


def _native_fp8_scaled_mm(
    a_2d: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    scaling_mode: str,
    fast_accum: bool | None,
    out_dtype: torch.dtype,
    tracker: FallbackTracker | None,
    stage: str,
) -> torch.Tensor | None:
    """Execute native CUDA FP8 GEMM a_2d @ w_fp8.t() using pre-packed frozen weights."""
    m, k = a_2d.shape
    n, k_w = w_fp8.shape
    if k != k_w or (k % 16 != 0) or (n % 16 != 0):
        if tracker is not None:
            tracker.record(
                "fp8_scaled_mm_fallback",
                f"{stage} unaligned shape ({m},{k}) x ({n},{k_w}) for torch._scaled_mm",
                expected=False,
            )
        return None

    pad_m = (-m) % 16
    a_work = F.pad(a_2d, (0, 0, 0, pad_m)) if pad_m else a_2d
    mm_out_dtype = torch.bfloat16 if (scaling_mode == "rowwise" and out_dtype == torch.float32) else out_dtype

    try:
        qa, sa = quantize_fp8_dynamic(a_work, scaling_mode=scaling_mode)
        kwargs: dict[str, object] = {
            "scale_a": sa,
            "scale_b": w_scale,
            "out_dtype": mm_out_dtype,
        }
        if fast_accum is not None:
            kwargs["use_fast_accum"] = fast_accum
        out = torch._scaled_mm(qa, w_fp8.t(), **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        if pad_m:
            out = out[:m]
        return out.to(out_dtype) if out.dtype != out_dtype else out
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError) as exc:
        if tracker is not None:
            tracker.record(
                "fp8_scaled_mm_fallback",
                f"{stage} torch._scaled_mm ({scaling_mode}) failed: {exc}",
                expected=False,
            )
        return None


# ---------------------------------------------------------------------------
# Block-32 Symmetric INT4 Packed Nibbles (uint8) + FP16 Scales (Row-Independent)
# ---------------------------------------------------------------------------


def _pad_last_dim_block32(x: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Pad along the last dimension to a multiple of 32 so partial blocks never cross rows."""
    if x.ndim == 0:
        x = x.unsqueeze(0)
    last = x.shape[-1]
    pad = (-last) % _INT4_BLOCK_SIZE
    if pad:
        x = F.pad(x, (0, pad))
    return x.contiguous(), pad


def _torch_pack_int4_block32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    padded, _ = _pad_last_dim_block32(x)
    blocks = padded.reshape(-1, _INT4_BLOCK_SIZE)
    amax = blocks.abs().amax(dim=-1, keepdim=True).float().clamp(min=1e-12)
    scale = amax / 7.0
    q = torch.round(blocks.float() / scale).clamp(-7.0, 7.0).to(torch.int8)
    u = (q + 8).to(torch.uint8).view(-1, 16, 2)
    packed = (u[..., 0] | (u[..., 1] << 4)).contiguous()
    scales_fp16 = scale.squeeze(-1).clamp(min=1e-7).to(torch.float16).contiguous()
    return packed, scales_fp16


def _torch_unpack_int4_block32(
    packed: torch.Tensor,
    scales_fp16: torch.Tensor,
    orig_shape: torch.Size | tuple[int, ...],
    orig_dtype: torch.dtype,
) -> torch.Tensor:
    shape = torch.Size(orig_shape)
    lo = (packed & 0x0F).to(torch.int8) - 8
    hi = ((packed >> 4) & 0x0F).to(torch.int8) - 8
    q = torch.stack((lo, hi), dim=-1).view(-1, _INT4_BLOCK_SIZE)
    deq = q.to(torch.float32) * scales_fp16.to(torch.float32).unsqueeze(-1)
    if len(shape) == 0:
        return deq.reshape(-1)[0].to(orig_dtype)
    last = shape[-1]
    pad = (-last) % _INT4_BLOCK_SIZE
    padded_last = last + pad
    deq = deq.reshape(*shape[:-1], padded_last)
    if pad:
        deq = deq[..., :last]
    return deq.contiguous().to(orig_dtype)


def _triton_pack_int4_block32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    padded, _ = _pad_last_dim_block32(x)
    flat = padded.reshape(-1)
    n_groups = flat.numel() // _INT4_BLOCK_SIZE
    packed = torch.empty((n_groups, 16), device=flat.device, dtype=torch.uint8)
    scales_fp16 = torch.empty((n_groups,), device=flat.device, dtype=torch.float16)
    block_groups = 16
    grid = (triton.cdiv(n_groups, block_groups),)
    _triton_pack_int4_block32_kernel[grid](
        flat, packed, scales_fp16, n_groups, BLOCK_GROUPS=block_groups, num_warps=4
    )
    return packed, scales_fp16


def _triton_unpack_int4_block32(
    packed: torch.Tensor,
    scales_fp16: torch.Tensor,
    orig_shape: torch.Size | tuple[int, ...],
    orig_dtype: torch.dtype,
) -> torch.Tensor:
    shape = torch.Size(orig_shape)
    n_groups = packed.shape[0]
    out_flat = torch.empty((n_groups * _INT4_BLOCK_SIZE,), device=packed.device, dtype=orig_dtype)
    block_groups = 16
    grid = (triton.cdiv(n_groups, block_groups),)
    _triton_unpack_int4_block32_kernel[grid](
        packed.contiguous(),
        scales_fp16.contiguous(),
        out_flat,
        n_groups,
        BLOCK_GROUPS=block_groups,
        num_warps=4,
    )
    if len(shape) == 0:
        return out_flat[0]
    last = shape[-1]
    pad = (-last) % _INT4_BLOCK_SIZE
    padded_last = last + pad
    out = out_flat.reshape(*shape[:-1], padded_last)
    if pad:
        out = out[..., :last]
    return out.contiguous()


def pack_int4_block32(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack tensor into row-independent Block-32 INT4 nibbles (uint8) + FP16 scales (~0.5625 B/elem)."""
    if x.is_cuda and _probe_triton_int4(x.device):
        return _triton_pack_int4_block32(x)
    return _torch_pack_int4_block32(x)


def unpack_int4_block32(
    packed: torch.Tensor,
    scales_fp16: torch.Tensor,
    orig_shape: torch.Size | tuple[int, ...],
    orig_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize packed Block-32 INT4 nibbles + FP16 scales back to orig_shape / orig_dtype."""
    if packed.is_cuda and _probe_triton_int4(packed.device):
        return _triton_unpack_int4_block32(packed, scales_fp16, orig_shape, orig_dtype)
    return _torch_unpack_int4_block32(packed, scales_fp16, orig_shape, orig_dtype)


@contextmanager
def int4_saved_activations_context(
    model: nn.Module,
    *,
    enabled: bool,
    working_dtype: torch.dtype,
    min_numel: int = 4096,
    min_last_dim: int = 128,
) -> Iterator[None]:
    """Backward-only saved activation compression for 3D MLP/hidden activations.

    Forward pass values are never modified; only tensors saved by autograd for backward
    (e.g., SwiGLU gate/up and hidden norm inputs) are compressed to packed Block-32 INT4
    nibbles + FP16 scales and dequantized during backward.
    """
    if not enabled:
        yield
        return

    skip_ptrs: set[int] = set()
    for p in model.parameters():
        skip_ptrs.add(p.data_ptr())
    for b in model.buffers():
        skip_ptrs.add(b.data_ptr())

    def pack_hook(tensor: torch.Tensor):
        if (
            tensor.is_floating_point()
            and tensor.dtype == working_dtype
            and tensor.ndim == 3
            and tensor.shape[-1] >= min_last_dim
            and tensor.numel() >= min_numel
            and not isinstance(tensor, nn.Parameter)
            and tensor.data_ptr() not in skip_ptrs
        ):
            packed, scales = pack_int4_block32(tensor)
            return (_INT4_PACK_TAG, packed, scales, tensor.shape, tensor.dtype)
        return tensor

    def unpack_hook(obj):
        if isinstance(obj, tuple) and len(obj) == 5 and obj[0] == _INT4_PACK_TAG:
            _, packed, scales, orig_shape, orig_dtype = obj
            return unpack_int4_block32(packed, scales, orig_shape, orig_dtype)
        return obj

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        yield


# ---------------------------------------------------------------------------
# Custom Autograd Functions & PrecisionLoRALinear
# ---------------------------------------------------------------------------


class _FrozenLowPLinearFn(torch.autograd.Function):
    """Frozen base linear using pre-packed cached FP8/FP4 weights (fwd + bwd dX, zero x save)."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        w_fwd: torch.Tensor,
        w_fwd_scale: torch.Tensor | None,
        w_bwd: torch.Tensor,
        w_bwd_scale: torch.Tensor | None,
        bias: torch.Tensor | None,
        weight_mode: str,
        native_fp8_mode: str | None,
        fp8_fast_accum: bool | None,
        tracker: FallbackTracker | None,
        attempted_native_fp8: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        out: torch.Tensor | None = None

        if weight_mode in ("fp8", "fp4_adjoint"):
            if native_fp8_mode is not None and w_fwd_scale is not None:
                out = _native_fp8_scaled_mm(
                    x_2d,
                    w_fwd,
                    w_fwd_scale,
                    scaling_mode=native_fp8_mode,
                    fast_accum=fp8_fast_accum,
                    out_dtype=x_2d.dtype,
                    tracker=tracker,
                    stage="forward",
                )
                if out is None:
                    w_deq = _dequantize_packed_fp8_weight(w_fwd, w_fwd_scale, x_2d.dtype)
                    out = F.linear(x_2d, w_deq, None)
            else:
                if attempted_native_fp8 and tracker is not None:
                    tracker.record(
                        "fp8_mm_fallback",
                        f"Native FP8 GEMM unavailable/unaligned for {tuple(x_2d.shape)}, {tuple(w_fwd.shape)}",
                        expected=False,
                    )
                xq = quantize_dequantize_fp8_e4m3_rowwise(x_2d)
                out = F.linear(xq, w_fwd, None)
        else:
            out = F.linear(x_2d, w_fwd, None)

        if bias is not None:
            out = out + bias

        # Frozen base weights require no dW; only cached backward weight/scale are needed for dX.
        if w_bwd_scale is not None:
            ctx.save_for_backward(w_bwd, w_bwd_scale)
            ctx.has_bwd_scale = True
        else:
            ctx.save_for_backward(w_bwd)
            ctx.has_bwd_scale = False
        ctx.weight_mode = weight_mode
        ctx.native_fp8_mode = native_fp8_mode
        ctx.fp8_fast_accum = fp8_fast_accum
        ctx.tracker = tracker
        ctx.in_features = orig_shape[-1]
        return out.reshape(*orig_shape[:-1], w_fwd.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.has_bwd_scale:
            w_bwd, w_bwd_scale = ctx.saved_tensors
        else:
            (w_bwd,) = ctx.saved_tensors
            w_bwd_scale = None

        orig_shape = grad_output.shape
        dy_2d = grad_output.reshape(-1, orig_shape[-1])

        if ctx.weight_mode == "fp4_adjoint":
            # Cached NVFP4 E2M1 1x16 block-scaled adjoint weight (shape N x K).
            dx_2d = dy_2d @ w_bwd
        elif ctx.weight_mode == "fp8":
            if ctx.native_fp8_mode is not None and w_bwd_scale is not None:
                dx_2d = _native_fp8_scaled_mm(
                    dy_2d,
                    w_bwd,
                    w_bwd_scale,
                    scaling_mode=ctx.native_fp8_mode,
                    fast_accum=ctx.fp8_fast_accum,
                    out_dtype=dy_2d.dtype,
                    tracker=ctx.tracker,
                    stage="backward",
                )
                if dx_2d is None:
                    w_deq = _dequantize_packed_fp8_weight(w_bwd, w_bwd_scale, dy_2d.dtype)
                    dx_2d = F.linear(dy_2d, w_deq, None)
            else:
                # Emulated rowwise weight adjoint keeps dy in working precision.
                dx_2d = dy_2d @ w_bwd
        else:
            dx_2d = dy_2d @ w_bwd

        return (
            dx_2d.reshape(*orig_shape[:-1], ctx.in_features),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


class _LoRABranchCompressedActFn(torch.autograd.Function):
    """Exact forward LoRA branch with backward-only Block-32 INT4 packed activation saves."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        # Exact forward activation path (zero INT4 forward corruption).
        h = F.linear(x_2d, lora_A)
        out = F.linear(h, lora_B) * scaling
        # Save packed Block-32 INT4 nibbles + FP16 scales for dA in backward instead of full x.
        x_packed, x_scales = pack_int4_block32(x_2d)
        ctx.save_for_backward(x_packed, x_scales, h, lora_A, lora_B)
        ctx.x_2d_shape = x_2d.shape
        ctx.x_orig_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.scaling = scaling
        return out.reshape(*orig_shape[:-1], lora_B.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        x_packed, x_scales, h, lora_A, lora_B = ctx.saved_tensors
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1]) * ctx.scaling
        x_deq = unpack_int4_block32(x_packed, x_scales, ctx.x_2d_shape, ctx.x_dtype)

        grad_lora_B = dy_2d.t().matmul(h).to(lora_B.dtype)
        dh = dy_2d.matmul(lora_B)
        grad_lora_A = dh.t().matmul(x_deq).to(lora_A.dtype)
        dx_2d = dh.matmul(lora_A)
        return dx_2d.reshape(ctx.x_orig_shape), grad_lora_A, grad_lora_B, None


class PrecisionLoRALinear(nn.Module):
    """Frozen base linear + trainable LoRA adapter with cached low-precision weights."""

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        spec: RegimeSpec,
        use_native_fp8: bool,
        tracker: FallbackTracker | None = None,
        *,
        fp8_scaling_mode: str | None = None,
        fp8_fast_accum: bool | None = True,
        release_base_weight: bool = False,
    ) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.scaling = alpha / float(r)
        self.spec = spec
        self.tracker = tracker if tracker is not None else FallbackTracker()
        self._tracker = self.tracker

        base_w = base.weight.detach()
        device = base_w.device
        dtype = base_w.dtype

        if base.bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

        # Determine effective native FP8 mode for this layer.
        aligned_16 = (self.in_features % 16 == 0) and (self.out_features % 16 == 0)
        self._attempted_native_fp8 = bool(use_native_fp8 and spec.weight_mode in ("fp8", "fp4_adjoint"))
        if self._attempted_native_fp8:
            if fp8_scaling_mode is None:
                fp8_scaling_mode, fp8_fast_accum = detect_native_fp8_config(device)
            if not aligned_16:
                fp8_scaling_mode = None
        else:
            fp8_scaling_mode = None

        self.use_native_fp8 = fp8_scaling_mode is not None
        self._native_fp8_mode = fp8_scaling_mode
        self._fp8_fast_accum = fp8_fast_accum

        # Register non-persistent cached weight buffers so load_state_dict() never overwrites
        # regime-specific quantized caches when copying base+LoRA weights between layers.
        self.weight: nn.Parameter | None = None
        self.register_buffer("w_fwd", None, persistent=False)
        self.register_buffer("w_fwd_scale", None, persistent=False)
        self.register_buffer("w_bwd", None, persistent=False)
        self.register_buffer("w_bwd_scale", None, persistent=False)

        if spec.weight_mode == "bf16":
            self.weight = nn.Parameter(base_w.clone(), requires_grad=False)
        else:
            self._rebuild_weight_caches(base_w)
            if not release_base_weight:
                self.weight = nn.Parameter(base_w.clone(), requires_grad=False)

        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def _rebuild_weight_caches(self, base_w: torch.Tensor) -> None:
        if self.spec.weight_mode == "fp8":
            if self._native_fp8_mode is not None:
                w_fwd_fp8, w_fwd_scale, w_bwd_fp8, w_bwd_scale = prepack_frozen_fp8_weight(
                    base_w, scaling_mode=self._native_fp8_mode
                )
                self.w_fwd = w_fwd_fp8
                self.w_fwd_scale = w_fwd_scale
                self.w_bwd = w_bwd_fp8
                self.w_bwd_scale = w_bwd_scale
            else:
                w_emul = quantize_dequantize_fp8_e4m3_rowwise(base_w).contiguous()
                self.w_fwd = w_emul
                self.w_bwd = w_emul
                self.w_fwd_scale = None
                self.w_bwd_scale = None
        elif self.spec.weight_mode == "fp4_adjoint":
            if self._native_fp8_mode is not None:
                w_fwd_fp8, w_fwd_scale, _, _ = prepack_frozen_fp8_weight(
                    base_w, scaling_mode=self._native_fp8_mode
                )
                self.w_fwd = w_fwd_fp8
                self.w_fwd_scale = w_fwd_scale
            else:
                self.w_fwd = quantize_dequantize_fp8_e4m3_rowwise(base_w).contiguous()
                self.w_fwd_scale = None
            self.w_bwd = _precompute_e2m1_block16_chunked(
                base_w, block_size=16, frobenius_rescale=True
            )
            self.w_bwd_scale = None
        else:
            raise ValueError(f"Unknown weight_mode: {self.spec.weight_mode}")

    def _load_from_state_dict(
        self,
        state_dict,
        prefix,
        local_metadata,
        strict,
        missing_keys,
        unexpected_keys,
        error_msgs,
    ) -> None:
        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )
        if self.spec.weight_mode != "bf16" and self.weight is not None:
            self._rebuild_weight_caches(self.weight.detach())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.weight_mode == "bf16":
            assert self.weight is not None
            base_out = F.linear(x, self.weight, self.bias)
        else:
            assert self.w_fwd is not None and self.w_bwd is not None
            base_out = _FrozenLowPLinearFn.apply(
                x,
                self.w_fwd,
                self.w_fwd_scale,
                self.w_bwd,
                self.w_bwd_scale,
                self.bias,
                self.spec.weight_mode,
                self._native_fp8_mode,
                self._fp8_fast_accum,
                self.tracker,
                self._attempted_native_fp8,
            )

        if self.spec.act_compress == "int4_block32":
            lora_out = _LoRABranchCompressedActFn.apply(x, self.lora_A, self.lora_B, self.scaling)
        else:
            lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out


def apply_precision_lora(
    model: nn.Module,
    *,
    spec: RegimeSpec,
    lora_r: int,
    lora_alpha: float,
    target_suffixes: tuple[str, ...],
    tracker: FallbackTracker,
    seed: int = 1337,
    release_base_weight: bool = True,
) -> tuple[nn.Module, str]:
    """Freeze base model and replace matching Linear layers with PrecisionLoRALinear.

    Returns (model, precision_mode) where precision_mode is 'native', 'emulated', or 'mixed'.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    device = next(model.parameters()).device
    fp8_scaling_mode, fp8_fast_accum = detect_native_fp8_config(device)
    native_fp8 = fp8_scaling_mode is not None

    if (
        spec.weight_mode != "bf16"
        and device.type == "cuda"
        and not native_fp8
        and torch.cuda.get_device_capability(device) >= (8, 9)
    ):
        tracker.record("fp8_mm_fallback", "Missing torch FP8 support on SM89+", expected=False)

    if spec.weight_mode == "bf16":
        precision_mode = "native" if device.type == "cuda" else "emulated"
        if device.type != "cuda":
            tracker.record("fp32_control", "Non-CUDA control runs in FP32")
    elif spec.weight_mode == "fp8":
        if native_fp8:
            precision_mode = "native" if spec.act_compress == "none" else "mixed"
            if fp8_scaling_mode == "tensorwise":
                tracker.record(
                    "fp8_tensorwise_scaling",
                    f"Device {device} uses tensorwise torch._scaled_mm (rowwise scaling unsupported on this GPU/PyTorch)",
                    expected=True,
                )
        else:
            precision_mode = "emulated"
            tracker.record(
                "fp8_emulation",
                f"Device {device} lacks native SM89+ _scaled_mm FP8; using emulated E4M3 numerics",
                expected=True,
            )
    elif spec.weight_mode == "fp4_adjoint":
        precision_mode = "emulated"
        tracker.record(
            "fp4_adjoint_emulation",
            "NVFP4 E2M1 1x16 backward adjoint uses exact software E2M1 numerics probe (no PTX SM100 kernel wired yet)",
            expected=True,
        )
    else:
        raise ValueError(f"Unknown weight_mode: {spec.weight_mode}")

    # Deterministic LoRA initialization identical across every regime for exact Step-1/2 grad parity.
    gen_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed + 10_000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 10_000)

    try:
        targets: list[tuple[nn.Module, str, nn.Linear]] = []
        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            leaf = full_name.split(".")[-1]
            if leaf not in target_suffixes:
                continue
            parent_name = ".".join(full_name.split(".")[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            targets.append((parent, leaf, module))

        for parent, leaf, module in targets:
            wrapped = PrecisionLoRALinear(
                module,
                r=lora_r,
                alpha=lora_alpha,
                spec=spec,
                use_native_fp8=native_fp8,
                tracker=tracker,
                fp8_scaling_mode=fp8_scaling_mode,
                fp8_fast_accum=fp8_fast_accum,
                release_base_weight=release_base_weight,
            )
            setattr(parent, leaf, wrapped)
        del targets
    finally:
        torch.set_rng_state(gen_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return model, precision_mode


# ---------------------------------------------------------------------------
# Chunked Linear Cross-Entropy (Liger FLCE on CUDA + Checkpointed PyTorch Fallback)
# ---------------------------------------------------------------------------


class _FrozenLinearChunkedCEFn(torch.autograd.Function):
    """Exact single-pass in-place chunked linear CE for frozen lm_head (zero dW, ~0.6 GiB peak).

    Avoids materializing full [N, V] logits/softmax AND avoids tiny-chunk weight re-reads or
    unnecessary dW matmuls when lm_head.weight is frozen (LoRA SFT). 100% CUDA-graph safe.
    """

    @staticmethod
    def forward(
        ctx,
        hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        labels: torch.Tensor,
        chunk_rows: int,
        ignore_index: int,
    ) -> torch.Tensor:
        h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1]).contiguous()
        y_shift = labels[:, 1:].reshape(-1).contiguous()
        w = lm_head_weight if lm_head_weight.dtype == h_shift.dtype else lm_head_weight.to(h_shift.dtype)

        n_tokens = h_shift.shape[0]
        valid_count = (y_shift != ignore_index).sum().to(torch.float32)
        inv_valid = torch.where(valid_count > 0.0, 1.0 / valid_count.clamp(min=1.0), valid_count.new_zeros(()))

        total_loss = h_shift.new_zeros((), dtype=torch.float32)
        grad_h = torch.empty_like(h_shift)

        for start in range(0, n_tokens, chunk_rows):
            end = min(start + chunk_rows, n_tokens)
            hc = h_shift[start:end]
            yc = y_shift[start:end]
            logits = F.linear(hc, w).float()
            lse = torch.logsumexp(logits, dim=-1, keepdim=True)

            mask = yc != ignore_index
            safe_y = torch.where(mask, yc, torch.zeros_like(yc))
            target_logits = logits.gather(-1, safe_y.unsqueeze(-1)).squeeze(-1)
            total_loss = total_loss + torch.where(
                mask, lse.squeeze(-1) - target_logits, logits.new_zeros(())
            ).sum()

            # In-place softmax gradient: d_logits = (softmax(logits) - one_hot(y)) / valid_count.
            logits.sub_(lse).exp_()
            logits.scatter_add_(-1, safe_y.unsqueeze(-1), -mask.to(logits.dtype).unsqueeze(-1))
            logits.mul_(mask.to(logits.dtype).unsqueeze(-1) * inv_valid)
            grad_h[start:end] = logits.to(w.dtype) @ w

        ctx.save_for_backward(grad_h)
        ctx.orig_shape = hidden.shape
        return total_loss * inv_valid

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (grad_h,) = ctx.saved_tensors
        b, s, h = ctx.orig_shape
        grad_hidden = torch.zeros(ctx.orig_shape, device=grad_h.device, dtype=grad_h.dtype)
        grad_hidden[:, :-1, :] = (grad_h * grad_output.to(grad_h.dtype)).view(b, s - 1, h)
        return grad_hidden, None, None, None, None


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_rows: int = 1024,
    ignore_index: int = -100,
    tracker: FallbackTracker | None = None,
) -> torch.Tensor:
    """Memory-bounded chunked linear cross-entropy.

    For frozen lm_head (LoRA SFT), uses exact single-pass in-place chunked linear CE
    (skips unused dW and reads lm_head once per chunk_rows tokens, CUDA-graph safe).
    When lm_head requires_grad on CUDA, uses Liger FLCE when available.
    """
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    if not lm_head_weight.requires_grad:
        return _FrozenLinearChunkedCEFn.apply(
            hidden, lm_head_weight, labels, chunk_rows, ignore_index
        )
    # Causal LM shift: hidden[:, :-1] predicts labels[:, 1:].
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1]).contiguous()
    y_shift = labels[:, 1:].reshape(-1).contiguous()

    capturing = hidden.is_cuda and torch.cuda.is_current_stream_capturing()
    valid_count = (y_shift != ignore_index).sum()
    if not capturing and not valid_count:
        return h_shift[:0].float().sum() + lm_head_weight[:0].float().sum()

    if hidden.is_cuda:
        tracker = tracker or FallbackTracker()
        loss_fn = _LIGER_FLCE_CACHE.get(ignore_index)
        if loss_fn is None:
            try:
                from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore

                loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index)
                _LIGER_FLCE_CACHE[ignore_index] = loss_fn
            except ImportError:
                tracker.record("chunked_ce_fallback", "Optional Liger unavailable, using PyTorch")
                loss_fn = None

        if loss_fn is not None:
            try:
                w_head = lm_head_weight if lm_head_weight.dtype == h_shift.dtype else lm_head_weight.to(h_shift.dtype)
                return loss_fn(w_head.contiguous(), h_shift, y_shift)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError) as exc:
                cap = torch.cuda.get_device_capability(hidden.device)
                tracker.record(
                    "chunked_ce_runtime_fallback",
                    f"Liger FLCE runtime failure on sm_{cap[0]}{cap[1]} ({exc}); falling back to PyTorch chunked CE",
                    expected=(cap < (8, 0)),
                )

    # Recompute each chunk on backward so autograd never retains all vocabulary logits.
    def chunk_loss(h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        logits = F.linear(h, lm_head_weight).float()
        return F.cross_entropy(logits, y, ignore_index=ignore_index, reduction="sum")

    n_tokens = h_shift.shape[0]
    total_loss = hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, n_tokens, chunk_rows):
        end = min(start + chunk_rows, n_tokens)
        h_chunk = h_shift[start:end]
        y_chunk = y_shift[start:end]
        total_loss = total_loss + checkpoint(
            chunk_loss, h_chunk, y_chunk, use_reentrant=False, preserve_rng_state=False
        )
    valid_f = valid_count.to(torch.float32)
    return torch.where(
        valid_f > 0.0,
        total_loss / valid_f.clamp(min=1.0),
        h_shift[:0].float().sum() + lm_head_weight[:0].float().sum(),
    )


# ---------------------------------------------------------------------------
# Optimizers (AdamW + Minimal Newton-Schulz Muon for 2D LoRA Adapters)
# ---------------------------------------------------------------------------


def _newton_schulz5(grad: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization (standard Muon coefficients)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = grad.bfloat16() if grad.is_cuda else grad.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.t()
    x = x / (x.norm() + eps)
    for _ in range(steps):
        gram = x @ x.t()
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.t()
    return x


class LoRAMuon(torch.optim.Optimizer):
    """Minimal CUDA-graph-safe Muon optimizer for 2D LoRA matrices (A, B)."""

    def __init__(
        self,
        params: list[nn.Parameter],
        lr: float = 1e-4,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        weight_decay: float = 0.01,
    ) -> None:
        defaults = {
            "lr": lr,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "weight_decay": weight_decay,
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable | None = None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            wd = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                buf = state.get("momentum_buffer")
                if buf is None:
                    buf = torch.zeros_like(g)
                    state["momentum_buffer"] = buf
                buf.mul_(momentum).add_(g)
                update = g.add(buf, alpha=momentum) if nesterov else buf

                if p.ndim == 2 and min(p.shape) >= 2:
                    orth = _newton_schulz5(update, steps=ns_steps).to(p.dtype)
                    scale = max(1.0, float(p.size(0)) / float(p.size(1))) ** 0.5
                    update = orth * scale

                if wd != 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(update, alpha=-lr)

        return loss


def make_optimizer(
    params: list[nn.Parameter],
    *,
    lr: float,
    use_fused: bool,
    device: torch.device,
    tracker: FallbackTracker,
    optimizer_name: str = "adamw",
    capturable: bool = False,
) -> torch.optim.Optimizer:
    if optimizer_name == "muon":
        return LoRAMuon(params, lr=lr)
    if optimizer_name != "adamw":
        raise ValueError(f"Unsupported optimizer_name: {optimizer_name!r} (expected 'adamw' or 'muon')")

    if use_fused and device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, fused=True, capturable=capturable)
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError, ValueError) as exc:
            tracker.record("adamw_fused_fallback", f"fused AdamW failed ({exc}); using standard AdamW", expected=False)
    if capturable and device.type == "cuda":
        return torch.optim.AdamW(params, lr=lr, capturable=True)
    return torch.optim.AdamW(params, lr=lr)


def maybe_compile_step(
    fn: Callable,
    *,
    enable: bool,
    device: torch.device,
    tracker: FallbackTracker,
    mode: str = "default",
) -> Callable:
    if not enable:
        return fn
    if device.type != "cuda":
        tracker.record("compile_skip_non_cuda", f"Skipping torch.compile on non-CUDA device {device.type}", expected=True)
        return fn
    try:
        return torch.compile(fn, mode=mode)
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError, ValueError) as exc:
        tracker.record("compile_fallback", f"torch.compile unavailable ({exc}); running eager", expected=False)
        return fn
