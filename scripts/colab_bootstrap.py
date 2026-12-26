#!/usr/bin/env python3
"""Bootstrap & sweep runner executed INSIDE a Google Colab GPU VM."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

SUPPORTED_GPUS = ("H100", "A100", "G4", "L4")


def _set_caches() -> Path:
    cache_root = Path("/content/pcb_cache")
    for sub in ("hf", "triton", "inductor", "pip", "uv"):
        (cache_root / sub).mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "hf"))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(cache_root / "hf" / "hub"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "inductor"))
    os.environ.setdefault("PIP_CACHE_DIR", str(cache_root / "pip"))
    os.environ.setdefault("UV_CACHE_DIR", str(cache_root / "uv"))
    return cache_root


def _ensure_gpu_deps(skip_install: bool) -> None:
    if skip_install:
        return
    pkgs = ["transformers>=4.46", "peft>=0.13", "accelerate>=1.0", "liger-kernel>=0.5"]
    cmd = ["uv", "pip", "install", "--system", "-q", *pkgs]
    try:
        subprocess.run(cmd, check=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def _verify_cuda_kernels(device) -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from precision_cliff.regimes import (
        REGIME_SPECS,
        FallbackTracker,
        PrecisionLoRALinear,
        _probe_triton_fp8_quant,
        _probe_triton_int4,
        chunked_linear_cross_entropy,
        detect_native_fp8_config,
        pack_int4_block32,
        unpack_int4_block32,
    )

    # 1. Verify Liger FLCE integration on CUDA against FP32 F.cross_entropy.
    try:
        import liger_kernel  # type: ignore

        liger_ver = getattr(liger_kernel, "__version__", "installed")
    except Exception as exc:
        liger_ver = f"MISSING ({exc})"

    torch.manual_seed(0)
    h = torch.randn((2, 17, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    w_train = torch.randn((256, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
    w_frozen = w_train.detach().clone()
    y = torch.randint(0, 256, (2, 17), device=device, dtype=torch.long)
    tracker = FallbackTracker(strict=False)
    # Verify Liger FLCE (trainable head) AND exact frozen-head chunked CE.
    loss_liger = chunked_linear_cross_entropy(h, w_train, y, tracker=tracker)
    loss_liger.backward()
    h2 = h.detach().clone().requires_grad_(True)
    loss_frozen = chunked_linear_cross_entropy(h2, w_frozen, y, chunk_rows=16, tracker=tracker)
    loss_frozen.backward()
    with torch.no_grad():
        logits_ref = F.linear(h[:, :-1, :].float(), w_frozen.float())
        loss_ref = F.cross_entropy(logits_ref.reshape(-1, 256), y[:, 1:].reshape(-1))
        liger_rel_err = abs(float(loss_liger.item()) - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-6)
        frozen_rel_err = abs(float(loss_frozen.item()) - float(loss_ref.item())) / max(abs(float(loss_ref.item())), 1e-6)
    flce_status = "Liger-FLCE" if not tracker.events else f"PyTorch-fallback ({tracker.events[0]['reason']})"
    print(
        f"=== Chunked CE Check: {flce_status} (rel_err={liger_rel_err:.6f}) | "
        f"Frozen-Chunked-CE (rel_err={frozen_rel_err:.6f}) | liger-kernel={liger_ver} ===",
        flush=True,
    )

    # 2. Verify native FP8 _scaled_mm (fwd + bwd) and Triton INT4 pack/unpack.
    fp8_mode, fp8_fast_accum = detect_native_fp8_config(device)
    tri_fp8 = _probe_triton_fp8_quant(device)
    tri_int4 = _probe_triton_int4(device)
    print(
        f"=== Kernel Probes: fp8_mode={fp8_mode or 'emulated'} | fast_accum={fp8_fast_accum} | "
        f"triton_fp8={tri_fp8} | triton_int4={tri_int4} ===",
        flush=True,
    )

    if fp8_mode is not None:
        base = nn.Linear(64, 64, bias=False, device=device, dtype=torch.bfloat16)
        fp8_tracker = FallbackTracker(strict=True)
        layer = PrecisionLoRALinear(
            base,
            r=8,
            alpha=16.0,
            spec=REGIME_SPECS["fp8_frozen_base"],
            use_native_fp8=True,
            fp8_scaling_mode=fp8_mode,
            fp8_fast_accum=fp8_fast_accum,
            release_base_weight=True,
            tracker=fp8_tracker,
        )
        assert layer.weight is None, "BF16 shadow weight should be released in native FP8 mode"
        x = torch.randn((2, 16, 64), device=device, dtype=torch.bfloat16, requires_grad=True)
        out = layer(x)
        out.sum().backward()
        assert x.grad is not None and torch.isfinite(x.grad).all().item()
        assert not fp8_tracker.events, f"Unexpected FP8 fallback events: {fp8_tracker.events}"
        print("=== Native FP8 Fwd+Bwd _scaled_mm Self-Test: PASS (0 fallbacks, BF16 shadow released) ===", flush=True)

    sample = torch.randn((4, 64), device=device, dtype=torch.bfloat16)
    packed, scales = pack_int4_block32(sample)
    unpacked = unpack_int4_block32(packed, scales, sample.shape, sample.dtype)
    assert packed.dtype == torch.uint8 and scales.dtype == torch.float16
    assert unpacked.shape == sample.shape and torch.isfinite(unpacked).all().item()
    print(
        f"=== INT4 Block-32 Pack/Unpack Self-Test: PASS ({sample.nbytes}B -> {packed.nbytes + scales.nbytes}B) ===",
        flush=True,
    )


def _load_profile_config(contract_path: Path, profile: str) -> dict:
    if contract_path.exists():
        data = json.loads(contract_path.read_text(encoding="utf-8"))
        key = "smoke_gpu_sweep" if profile == "smoke" else "default_gpu_sweep"
        if key in data:
            return dict(data[key])
    if profile == "smoke":
        return {
            "seq_lens": [1024, 4096],
            "batch_sizes": [1],
            "lora_r": 16,
            "lora_alpha": 32,
            "warmup_steps": 2,
            "measure_steps": 6,
            "repeats": 2,
            "seed": 1337,
        }
    return {
        "seq_lens": [1024, 4096, 8192],
        "batch_sizes": [1, 4],
        "lora_r": 32,
        "lora_alpha": 64,
        "warmup_steps": 3,
        "measure_steps": 12,
        "repeats": 3,
        "seed": 1337,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Colab GPU bootstrap for precision-cliff-bench")
    p.add_argument("--repo-dir", type=Path, default=Path("/content/precision-cliff-bench"))
    p.add_argument("--gpu", default="auto", choices=("auto", *SUPPORTED_GPUS))
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--cuda-graph", action="store_true")
    p.add_argument("--keep-base-weight", action="store_true")
    p.add_argument("--regimes", nargs="+", default=None)
    p.add_argument("--seq-lens", type=int, nargs="+", default=None)
    p.add_argument("--batch-sizes", type=int, nargs="+", default=None)
    p.add_argument("--out", type=Path, default=Path("/content/pcb_out/colab_sweep.jsonl"))
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--skip-install", action="store_true")
    p.add_argument("--allow-fallback", action="store_true")
    args = p.parse_args()

    cache_root = _set_caches()
    if args.allow_fallback:
        os.environ["PRECISION_CLIFF_STRICT_FALLBACK"] = "0"
    else:
        os.environ.setdefault("PRECISION_CLIFF_STRICT_FALLBACK", "1")

    _ensure_gpu_deps(args.skip_install)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "ERROR: CUDA not available in Colab runtime. Request a GPU with `colab new --gpu H100|A100|G4|L4`."
        )

    device = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(
        f"=== Colab GPU Ready: {name} | sm_{cap[0]}{cap[1]} | {vram:.1f} GiB | "
        f"torch {torch.__version__} | cache={cache_root} | "
        f"strict_fallback={os.environ.get('PRECISION_CLIFF_STRICT_FALLBACK')} ===",
        flush=True,
    )

    sys.path.insert(0, str(args.repo_dir / "src"))
    from precision_cliff.harness import run_sweep
    from precision_cliff.regimes import ALL_REGIMES
    from precision_cliff.roofline import detect_gpu_key

    detected_sku = detect_gpu_key(name)
    if args.gpu != "auto" and detected_sku is not None and not detected_sku.startswith(args.gpu):
        print(
            f"WARNING: Requested --gpu {args.gpu}, but runtime allocated {name} (detected={detected_sku}).",
            flush=True,
        )

    _verify_cuda_kernels(device)

    contract_path = args.repo_dir / "contract/phase0_contract.json"
    cfg = _load_profile_config(contract_path, args.profile)

    seq_lens = args.seq_lens if args.seq_lens is not None else list(cfg["seq_lens"])
    batch_sizes = args.batch_sizes if args.batch_sizes is not None else list(cfg["batch_sizes"])
    regimes = args.regimes if args.regimes is not None else list(ALL_REGIMES)
    lora_r = int(cfg["lora_r"])
    lora_alpha = float(cfg.get("lora_alpha", lora_r * 2))
    warmup = int(cfg["warmup_steps"])
    steps = int(cfg["measure_steps"])
    repeats = int(cfg["repeats"])
    seed = int(cfg.get("seed", 1337))

    print(
        f"=== Starting Sweep: model={args.model} | profile={args.profile} | optimizer={args.optimizer} | "
        f"cuda_graph={args.cuda_graph} | seq_lens={seq_lens} | batch_sizes={batch_sizes} | lora_r={lora_r} ===",
        flush=True,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    run_sweep(
        model_id=args.model,
        regimes=regimes,
        seq_lens=seq_lens,
        batch_sizes=batch_sizes,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        warmup_steps=warmup,
        measure_steps=steps,
        repeats=repeats,
        seed=seed,
        out_path=args.out,
        resume=not args.no_resume,
        device_str="cuda",
        contract_path=contract_path,
        lr=args.lr,
        optimizer_name=args.optimizer,
        use_cuda_graph=args.cuda_graph,
        release_base_weight=not args.keep_base_weight,
    )


if __name__ == "__main__":
    main()
