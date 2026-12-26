"""Precision regime builders, custom autograd low-precision LoRA layers, and strict fallback guard."""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint

from precision_cliff.numerics import (
    quantize_dequantize_e2m1_block16,
    quantize_dequantize_fp8_e4m3_rowwise,
    quantize_dequantize_int4_block32,
)

ALL_REGIMES = (
    "bf16_eager",
    "bf16_compiled",
    "bf16_chunked_ce",
    "fp8_frozen_base",
    "fp8_base_act_int4",
    "fp4_e2m1_adjoint",
)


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


def device_supports_native_fp8(device: torch.device) -> bool:
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    major, minor = torch.cuda.get_device_capability(device)
    return (major, minor) >= (8, 9) and hasattr(torch, "_scaled_mm") and hasattr(torch, "float8_e4m3fn")


def _try_native_fp8_mm(x_2d: torch.Tensor, w_2d: torch.Tensor) -> torch.Tensor | None:
    """Attempt native tensorwise CUDA FP8 GEMM via torch._scaled_mm (SM89+).

    Returns None if shape alignment (multiples of 16) or hardware fails so caller can fall back cleanly.
    """
    m, k = x_2d.shape
    n, k_w = w_2d.shape
    if k != k_w or (m % 16 != 0) or (n % 16 != 0) or (k % 16 != 0):
        return None
    try:
        x_f = x_2d.float()
        w_f = w_2d.float()
        sx = x_f.abs().amax().clamp(min=1e-12) / 448.0
        sw = w_f.abs().amax().clamp(min=1e-12) / 448.0
        qx = (x_f / sx).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        qw = (w_f / sw).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        # torch._scaled_mm expects (M, K) @ (K, N) with column-major second operand.
        out = torch._scaled_mm(
            qx,
            qw.t(),
            scale_a=sx.to(torch.float32),
            scale_b=sw.to(torch.float32),
            out_dtype=x_2d.dtype,
        )
        return out[0] if isinstance(out, tuple) else out
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError):
        return None


class _FrozenLowPLinearFn(torch.autograd.Function):
    """Frozen base projection with configurable forward/backward precision."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        weight_mode: str,
        tracker: FallbackTracker,
        use_native_fp8: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = x.reshape(-1, orig_shape[-1])
        out: torch.Tensor | None = None

        if weight_mode in ("fp8", "fp4_adjoint"):
            if use_native_fp8:
                out = _try_native_fp8_mm(x_2d, weight)
                if out is None:
                    tracker.record(
                        "fp8_mm_fallback",
                        f"Native FP8 GEMM failed for {tuple(x_2d.shape)}, {tuple(weight.shape)}",
                        expected=False,
                    )
            ctx.native_forward = out is not None
            if out is None:
                wq = quantize_dequantize_fp8_e4m3_rowwise(weight)
                xq = quantize_dequantize_fp8_e4m3_rowwise(x_2d)
                out = F.linear(xq, wq, None)
        else:
            out = F.linear(x_2d, weight, None)

        if bias is not None:
            out = out + bias

        ctx.save_for_backward(weight)
        ctx.weight_mode = weight_mode
        return out.reshape(*orig_shape[:-1], weight.shape[0])

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (weight,) = ctx.saved_tensors
        orig_shape = grad_output.shape
        dy_2d = grad_output.reshape(-1, orig_shape[-1])

        if ctx.weight_mode == "fp4_adjoint":
            # Exact NVFP4 E2M1 1x16 backward adjoint numerical model.
            w_adj = quantize_dequantize_e2m1_block16(weight, block_size=16, frobenius_rescale=True)
            dx_2d = dy_2d @ w_adj
        elif ctx.weight_mode == "fp8":
            # Match the tensorwise scale used by _scaled_mm, or the rowwise emulator.
            rows = weight.reshape(1, -1) if ctx.native_forward else weight
            w_adj = quantize_dequantize_fp8_e4m3_rowwise(rows).reshape_as(weight)
            dx_2d = dy_2d @ w_adj
        else:
            dx_2d = dy_2d @ weight

        return dx_2d.reshape(*orig_shape[:-1], weight.shape[1]), None, None, None, None, None


class _SavedInt4LinearFn(torch.autograd.Function):
    """Only dA consumes the saved input. dB consumes the original A projection."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, a: torch.Tensor) -> torch.Tensor:
        ctx.save_for_backward(quantize_dequantize_int4_block32(x), a)
        return F.linear(x, a)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved_x, a = ctx.saved_tensors
        dy = grad_output.reshape(-1, a.shape[0])
        dx = grad_output @ a if ctx.needs_input_grad[0] else None
        return dx, dy.t() @ saved_x.reshape(-1, a.shape[1])


class PrecisionLoRALinear(nn.Module):
    """Frozen base linear + trainable LoRA adapter with explicit precision-regime control."""

    def __init__(
        self,
        base: nn.Linear,
        r: int,
        alpha: float,
        spec: RegimeSpec,
        use_native_fp8: bool,
        tracker: FallbackTracker | None = None,
    ) -> None:
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.r = r
        self.scaling = alpha / float(r)
        self.spec = spec
        self.use_native_fp8 = use_native_fp8
        self.tracker = tracker or FallbackTracker()

        self.weight = nn.Parameter(base.weight.detach().clone(), requires_grad=False)
        if base.bias is not None:
            self.bias: nn.Parameter | None = nn.Parameter(base.bias.detach().clone(), requires_grad=False)
        else:
            self.bias = None

        device = self.weight.device
        dtype = self.weight.dtype
        self.lora_A = nn.Parameter(torch.empty((r, self.in_features), device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, r), device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.spec.weight_mode == "bf16" and self.spec.act_compress == "none":
            base_out = F.linear(x, self.weight, self.bias)
        else:
            base_out = _FrozenLowPLinearFn.apply(
                x,
                self.weight,
                self.bias,
                self.spec.weight_mode,
                self.tracker,
                self.use_native_fp8,
            )

        if self.spec.act_compress == "int4_block32":
            projected = _SavedInt4LinearFn.apply(x, self.lora_A)
        else:
            projected = F.linear(x, self.lora_A)
        lora_out = F.linear(projected, self.lora_B) * self.scaling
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
) -> tuple[nn.Module, str]:
    """Freeze base model and replace matching Linear layers with PrecisionLoRALinear.

    Returns (model, precision_mode) where precision_mode is 'native', 'emulated', or 'mixed'.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    device = next(model.parameters()).device
    native_fp8 = device_supports_native_fp8(device)

    if (spec.weight_mode != "bf16" and device.type == "cuda" and not native_fp8
            and torch.cuda.get_device_capability(device) >= (8, 9)):
        tracker.record("fp8_mm_fallback", "Missing torch FP8 support on SM89+", expected=False)

    if spec.weight_mode == "bf16":
        precision_mode = "native" if device.type == "cuda" else "emulated"
        if device.type != "cuda":
            tracker.record("fp32_control", "Non-CUDA control runs in FP32")
    elif spec.weight_mode == "fp8":
        if native_fp8:
            # Only the forward GEMM is native. dX still uses a dequantized weight.
            precision_mode = "mixed"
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

    # Deterministic LoRA initialization identical across every regime for exact Step-1 grad parity.
    gen_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed + 10_000)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 10_000)

    try:
        replacements: list[tuple[nn.Module, str, PrecisionLoRALinear]] = []
        for full_name, module in model.named_modules():
            if not isinstance(module, nn.Linear):
                continue
            leaf = full_name.split(".")[-1]
            if leaf not in target_suffixes:
                continue
            parent_name = ".".join(full_name.split(".")[:-1])
            parent = model.get_submodule(parent_name) if parent_name else model
            wrapped = PrecisionLoRALinear(
                module,
                r=lora_r,
                alpha=lora_alpha,
                spec=spec,
                use_native_fp8=native_fp8,
                tracker=tracker,
            )
            replacements.append((parent, leaf, wrapped))

        for parent, leaf, wrapped in replacements:
            setattr(parent, leaf, wrapped)
    finally:
        torch.set_rng_state(gen_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)

    return model, precision_mode


def chunked_linear_cross_entropy(
    hidden: torch.Tensor,
    lm_head_weight: torch.Tensor,
    labels: torch.Tensor,
    chunk_rows: int = 1024,
    ignore_index: int = -100,
    tracker: FallbackTracker | None = None,
) -> torch.Tensor:
    """Memory-bounded chunked linear cross-entropy (uses Liger FLCE on CUDA when available)."""
    if chunk_rows <= 0:
        raise ValueError("chunk_rows must be positive")
    # Causal LM shift: hidden[:, :-1] predicts labels[:, 1:].
    h_shift = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
    y_shift = labels[:, 1:].reshape(-1)

    total_valid = (y_shift != ignore_index).sum()
    if not total_valid:
        return h_shift[:0].float().sum() + lm_head_weight[:0].float().sum()

    if hidden.is_cuda:
        tracker = tracker or FallbackTracker()
        try:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # type: ignore
        except ImportError:
            tracker.record("chunked_ce_fallback", "Optional Liger unavailable, using PyTorch")
        else:
            try:
                loss_fn = LigerFusedLinearCrossEntropyLoss(ignore_index=ignore_index)
                return loss_fn(lm_head_weight, h_shift, y_shift)
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError) as exc:
                tracker.record("chunked_ce_fallback", f"Liger failed ({exc})", expected=False)

    # Recompute each chunk on backward so autograd never retains all vocabulary logits.
    def chunk_loss(h, y):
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
    return total_loss / total_valid


def make_optimizer(
    params: list[nn.Parameter],
    *,
    lr: float,
    use_fused: bool,
    device: torch.device,
    tracker: FallbackTracker,
) -> torch.optim.Optimizer:
    if use_fused and device.type == "cuda":
        try:
            return torch.optim.AdamW(params, lr=lr, fused=True)
        except torch.cuda.OutOfMemoryError:
            raise
        except (RuntimeError, TypeError, ValueError) as exc:
            tracker.record("adamw_fused_fallback", f"fused AdamW failed ({exc}); using standard AdamW", expected=False)
    return torch.optim.AdamW(params, lr=lr)


def maybe_compile_step(
    fn: Callable,
    *,
    enable: bool,
    device: torch.device,
    tracker: FallbackTracker,
) -> Callable:
    if not enable:
        return fn
    if device.type != "cuda":
        tracker.record("compile_skip_non_cuda", f"Skipping torch.compile on non-CUDA device {device.type}", expected=True)
        return fn
    try:
        return torch.compile(fn, mode="default")
    except torch.cuda.OutOfMemoryError:
        raise
    except (RuntimeError, TypeError, ValueError) as exc:
        tracker.record("compile_fallback", f"torch.compile unavailable ({exc}); running eager", expected=False)
        return fn
