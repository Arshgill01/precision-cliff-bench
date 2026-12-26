"""$0 Local Roofline & Precision-Budget Simulator across Colab & datacenter GPUs.

Extends comp-kit's roofline_sim.py with Colab SKUs (T4, L4, A100-40/80, G4, H100)
and dense 1B–30B model presets so theoretical ceilings can be paired directly
against measured tok/s and peak HBM.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass


@dataclass(frozen=True)
class GPUSpec:
    name: str
    arch: str
    sm: str
    hbm_gib: float
    hbm_tb_s: float
    bf16_tflops: float
    fp8_tflops: float  # 0.0 when no native FP8 tensor cores
    fp4_tflops: float  # 0.0 when no native FP4 tensor cores


@dataclass(frozen=True)
class ModelSpec:
    name: str
    layers: int
    hidden: int
    inter: int
    vocab: int


GPUS: dict[str, GPUSpec] = {
    "T4": GPUSpec("T4-16G", "Turing", "sm_75", 16.0, 0.32, 65.0, 0.0, 0.0),
    "L4": GPUSpec("L4-24G", "Ada", "sm_89", 24.0, 0.30, 121.0, 242.0, 0.0),
    "A100-40": GPUSpec("A100-40G", "Ampere", "sm_80", 40.0, 1.555, 312.0, 0.0, 0.0),
    "A100": GPUSpec("A100-80G", "Ampere", "sm_80", 80.0, 2.039, 312.0, 0.0, 0.0),
    "G4": GPUSpec("G4-Blackwell-96G", "Blackwell", "sm_120", 96.0, 1.792, 504.0, 1008.0, 2016.0),
    "H100": GPUSpec("H100-80G-SXM", "Hopper", "sm_90", 80.0, 3.35, 989.0, 1979.0, 0.0),
    "H200": GPUSpec("H200-141G", "Hopper", "sm_90", 141.0, 4.80, 989.0, 1979.0, 0.0),
    "B200": GPUSpec("B200-180G", "Blackwell", "sm_100", 178.4, 8.00, 2250.0, 4500.0, 9000.0),
}

MODEL_PRESETS: dict[str, ModelSpec] = {
    "tiny": ModelSpec("tiny-offline", layers=4, hidden=256, inter=768, vocab=4096),
    "qwen2.5-1.5b": ModelSpec("Qwen/Qwen2.5-1.5B", layers=28, hidden=1536, inter=8960, vocab=151936),
    "qwen2.5-3b": ModelSpec("Qwen/Qwen2.5-3B", layers=36, hidden=2048, inter=11008, vocab=151936),
    "llama3.2-1b": ModelSpec("meta-llama/Llama-3.2-1B", layers=16, hidden=2048, inter=8192, vocab=128256),
    "muse-30b": ModelSpec("Muse-Glimmer-30B", layers=52, hidden=6656, inter=19968, vocab=202048),
}


def detect_gpu_key(gpu_name: str) -> str | None:
    upper = gpu_name.upper()
    if "B200" in upper:
        return "B200"
    if "H200" in upper:
        return "H200"
    if "H100" in upper:
        return "H100"
    if "RTX PRO 6000" in upper or "G4" in upper.split():
        return "G4"
    if "A100" in upper:
        return "A100-40" if "40GB" in upper or "40G" in upper else "A100"
    if "L4" in upper.split():
        return "L4"
    if "T4" in upper:
        return "T4"
    return None


def estimate_step(
    *,
    gpu: GPUSpec,
    model: ModelSpec,
    tokens: int,
    precision: str,
    recompute_factor: float = 0.0,
    compute_eff: float | None = None,
) -> dict[str, float | str | bool]:
    """Compute first-principles roofline step time (ms) and tok/s for LoRA SFT.

    Frozen base linear FLOPs per token:
      forward (2*P) + dgrad (2*P) + optional activation recompute (2*P*recompute_factor).
    """
    base_params_layer = 4 * model.hidden * model.hidden + 3 * model.hidden * model.inter
    total_frozen_params = model.layers * base_params_layer + model.vocab * model.hidden
    flops_per_tok = (4.0 + 2.0 * recompute_factor) * total_frozen_params
    total_flops = flops_per_tok * tokens

    native = gpu.sm != "sm_75"  # T4 uses an FP16 proxy for BF16.
    if precision == "bf16":
        peak_tflops = gpu.bf16_tflops
        eff = compute_eff if compute_eff is not None else 0.65
        w_bytes = 2.0
    elif precision == "fp8":
        if gpu.fp8_tflops > 0:
            peak_tflops = gpu.fp8_tflops
            eff = compute_eff if compute_eff is not None else 0.60
            w_bytes = 1.03125  # 1B data + 1/32 scale
        else:
            native = False
            peak_tflops = gpu.bf16_tflops
            eff = compute_eff if compute_eff is not None else 0.55
            w_bytes = 2.0
    elif precision == "nvfp4":
        if gpu.fp4_tflops > 0:
            peak_tflops = gpu.fp4_tflops
            eff = compute_eff if compute_eff is not None else 0.50
            w_bytes = 0.5625  # 0.5B E2M1 + 1/16 FP8 scale
        elif gpu.fp8_tflops > 0:
            native = False
            peak_tflops = gpu.fp8_tflops
            eff = compute_eff if compute_eff is not None else 0.55
            w_bytes = 1.03125
        else:
            native = False
            peak_tflops = gpu.bf16_tflops
            eff = compute_eff if compute_eff is not None else 0.55
            w_bytes = 2.0
    else:
        raise ValueError(f"Unsupported precision: {precision}")

    weight_gib = (total_frozen_params * w_bytes) / (1024**3)
    hbm_bytes = total_frozen_params * w_bytes * (2.0 + recompute_factor)
    compute_ms = (total_flops / (peak_tflops * eff * 1e12)) * 1e3
    bw_ms = (hbm_bytes / (gpu.hbm_tb_s * 1e12)) * 1e3
    step_ms = max(compute_ms, bw_ms)
    tok_s = tokens / (step_ms / 1e3)
    return {
        "gpu": gpu.name,
        "model": model.name,
        "precision": precision,
        "native_tensor_cores": native,
        "tokens": tokens,
        "weight_gib": round(weight_gib, 3),
        "free_hbm_for_acts_gib": round(gpu.hbm_gib - weight_gib, 3),
        "compute_ms": round(compute_ms, 3),
        "weight_bw_ms": round(bw_ms, 3),
        "roofline_ms": round(step_ms, 3),
        "roofline_tok_s": round(tok_s, 1),
        "regime": "memory-bound" if bw_ms >= compute_ms else "compute-bound",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="$0 Roofline & Precision-Budget Simulator")
    parser.add_argument("--gpu", choices=tuple(GPUS.keys()), default="H100")
    parser.add_argument("--model", choices=tuple(MODEL_PRESETS.keys()), default="qwen2.5-1.5b")
    parser.add_argument("--tokens", type=int, nargs="+", default=[1024, 4096, 8192, 16384])
    args = parser.parse_args()

    gpu = GPUS[args.gpu]
    model = MODEL_PRESETS[args.model]
    rows = [
        estimate_step(gpu=gpu, model=model, tokens=t, precision=p)
        for t in args.tokens
        for p in ("bf16", "fp8", "nvfp4")
    ]
    print(
        json.dumps(
            {
                "gpu": gpu.name,
                "sm": gpu.sm,
                "model": model.name,
                "down_vs_gate_flops_per_byte": round(model.inter / model.hidden, 2),
                "estimates": rows,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
