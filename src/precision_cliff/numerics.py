"""Numerical fidelity primitives: batch digest, grad cosine similarity, FP8/INT4/E2M1 quantizers."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable

import torch

# Exact FP4 E2M1 positive representable grid (sign applied symmetrically).
_E2M1_POS_GRID = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_E2M1_MAX = 6.0
_FP8_E4M3_MAX = 448.0


def batch_digest_sha256(batches: Iterable[tuple[torch.Tensor, torch.Tensor]]) -> str:
    """Deterministic SHA-256 over all (input_ids, labels) tensors in a sweep."""
    h = hashlib.sha256()
    for inp, lbl in batches:
        h.update(inp.detach().cpu().contiguous().to(torch.int64).numpy().tobytes())
        h.update(lbl.detach().cpu().contiguous().to(torch.int64).numpy().tobytes())
    return h.hexdigest()


def relative_delta_pct(candidate: float, reference: float) -> float:
    denom = max(1e-12, abs(reference))
    return ((candidate - reference) / denom) * 100.0


def compare_grad_snapshots(
    candidate: dict[str, torch.Tensor],
    reference: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compare trainable LoRA gradient dicts by per-parameter cosine similarity and L2 error."""
    if not reference or candidate.keys() != reference.keys():
        raise ValueError("Gradient snapshots must cover the same nonempty parameter set.")
    common = sorted(reference)

    cosines: list[float] = []
    num_sq = 0.0
    den_sq = 0.0

    for name in common:
        if candidate[name].shape != reference[name].shape:
            raise ValueError(f"Gradient shape mismatch for {name}")
        g_c = candidate[name].detach().double().reshape(-1)
        g_r = reference[name].detach().double().reshape(-1)
        n_c = float(g_c.norm().item())
        n_r = float(g_r.norm().item())
        diff_sq = float((g_c - g_r).pow(2).sum().item())
        if not math.isfinite(n_c + n_r + diff_sq):
            raise ValueError(f"Non-finite gradient for {name}")
        num_sq += diff_sq
        den_sq += n_r * n_r
        if diff_sq == 0:
            cosines.append(1.0)
        elif n_c == 0 or n_r == 0:
            cosines.append(0.0)
        else:
            dot = float(torch.dot(g_c, g_r).item())
            cos = max(-1.0, min(1.0, dot / (n_c * n_r)))
            cosines.append(cos)

    l2_rel = math.sqrt(num_sq) / (math.sqrt(den_sq) if den_sq > 0 else 1e-12)
    return {
        "grad_cosine_sim_mean": sum(cosines) / len(cosines),
        "grad_cosine_sim_min": min(cosines),
        "grad_l2_rel_err": l2_rel,
        "num_params_compared": float(len(common)),
    }


def quantize_dequantize_fp8_e4m3_rowwise(x: torch.Tensor) -> torch.Tensor:
    """Row-wise FP8 E4M3FN quantize-dequantize (uses native float8_e4m3fn if supported)."""
    orig_dtype = x.dtype
    x_f = x.float()
    amax = x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / _FP8_E4M3_MAX
    scaled = (x_f / scale).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn") and x.device.type != "mps":
        q = scaled.to(torch.float8_e4m3fn).float()
    else:
        q = _round_fp8_e4m3_emulated(scaled)
    return (q * scale).to(orig_dtype)


def _round_fp8_e4m3_emulated(x: torch.Tensor) -> torch.Tensor:
    """Exact software round-to-nearest E4M3 (3 mantissa bits, exp bias 7)."""
    sign = torch.sign(x)
    ax = x.abs().clamp(max=_FP8_E4M3_MAX)
    # Normal range starts at 2^-6; subnormals step by 2^-9.
    sub_mask = ax < (2.0**-6)
    sub = torch.round(ax * (2.0**9)) * (2.0**-9)
    exp = torch.floor(torch.log2(ax.clamp(min=2.0**-6)))
    mant_step = torch.pow(2.0, exp - 3.0)
    norm = torch.round(ax / mant_step) * mant_step
    out = torch.where(sub_mask, sub, norm)
    return sign * out.clamp(max=_FP8_E4M3_MAX)


def quantize_dequantize_int4_block32(x: torch.Tensor, block_size: int = 32) -> torch.Tensor:
    """Block-32 symmetric INT4 ([-7..+7]) activation compression matching Halo Pattern 1.5."""
    pad = -x.shape[-1] % block_size
    padded = torch.nn.functional.pad(x.float(), (0, pad)) if pad else x.float()
    blocks = padded.reshape(-1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / 7.0
    q = torch.round(blocks / scale).clamp(-7.0, 7.0)
    return (q * scale).reshape_as(padded)[..., :x.shape[-1]].to(x.dtype)


def quantize_dequantize_e2m1_block16(
    x: torch.Tensor,
    block_size: int = 16,
    frobenius_rescale: bool = True,
) -> torch.Tensor:
    """NVFP4 E2M1 1x16 block-scaled quantize-dequantize with optional Frobenius energy rescale."""
    pad = -x.shape[-1] % block_size
    padded = torch.nn.functional.pad(x.float(), (0, pad)) if pad else x.float()
    blocks = padded.reshape(-1, block_size)
    amax = blocks.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
    scale = amax / _E2M1_MAX
    scaled = blocks / scale
    sign = torch.sign(scaled)
    mag = scaled.abs().clamp(max=_E2M1_MAX)

    grid = torch.tensor(_E2M1_POS_GRID, device=x.device, dtype=torch.float32)
    # At each midpoint select the code with an even low bit.
    mid = (grid[1:] + grid[:-1]) / 2
    idx = torch.bucketize(mag, mid)
    idx += ((idx % 2 == 1) & (mag == mid[idx.clamp_max(6)])).long()
    q = sign * grid[idx]
    deq = q * scale

    if frobenius_rescale:
        orig_norm = blocks.norm()
        deq_norm = deq.norm().clamp(min=1e-12)
        ratio = (orig_norm / deq_norm).clamp(0.95, 1.10)
        deq = deq * ratio

    return deq.reshape_as(padded)[..., :x.shape[-1]].to(x.dtype)
