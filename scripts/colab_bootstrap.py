#!/usr/bin/env python3
"""Bootstrap & sweep runner executed INSIDE a Google Colab GPU VM."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def _set_caches() -> None:
    cache_root = Path("/content/pcb_cache")
    cache_root.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache_root / "hf"))
    os.environ.setdefault("TRITON_CACHE_DIR", str(cache_root / "triton"))
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(cache_root / "inductor"))


def _ensure_gpu_deps(skip_install: bool) -> None:
    if skip_install:
        return
    pkgs = ["transformers>=4.46", "peft>=0.13", "accelerate>=1.0", "liger-kernel>=0.5"]
    cmd = ["uv", "pip", "install", "--system", "-q", *pkgs]
    try:
        subprocess.run(cmd, check=True)
    except FileNotFoundError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *pkgs], check=True)


def main() -> None:
    p = argparse.ArgumentParser(description="Colab GPU bootstrap for precision-cliff-bench")
    p.add_argument("--repo-dir", type=Path, default=Path("/content/precision-cliff-bench"))
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--profile", choices=("smoke", "full"), default="smoke")
    p.add_argument("--out", type=Path, default=Path("/content/pcb_out/colab_sweep.jsonl"))
    p.add_argument("--skip-install", action="store_true")
    args = p.parse_args()

    _set_caches()
    _ensure_gpu_deps(args.skip_install)

    import torch

    if not torch.cuda.is_available():
        raise SystemExit("ERROR: CUDA not available in Colab runtime. Request a GPU with `colab new --gpu H100|A100|G4|L4`.")

    name = torch.cuda.get_device_name(0)
    cap = torch.cuda.get_device_capability(0)
    vram = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"=== Colab GPU Ready: {name} | sm_{cap[0]}{cap[1]} | {vram:.1f} GiB | torch {torch.__version__} ===", flush=True)

    sys.path.insert(0, str(args.repo_dir / "src"))
    from precision_cliff.harness import run_sweep
    from precision_cliff.regimes import ALL_REGIMES

    if args.profile == "smoke":
        seq_lens, batch_sizes, lora_r, warmup, steps, repeats = [1024, 2048], [1], 16, 2, 6, 2
    else:
        seq_lens, batch_sizes, lora_r, warmup, steps, repeats = [1024, 4096, 8192], [1, 4], 32, 3, 12, 3

    args.out.parent.mkdir(parents=True, exist_ok=True)
    run_sweep(
        model_id=args.model,
        regimes=list(ALL_REGIMES),
        seq_lens=seq_lens,
        batch_sizes=batch_sizes,
        lora_r=lora_r,
        lora_alpha=float(lora_r * 2),
        warmup_steps=warmup,
        measure_steps=steps,
        repeats=repeats,
        seed=1337,
        out_path=args.out,
        resume=True,
        device_str="cuda",
        contract_path=args.repo_dir / "contract/phase0_contract.json",
    )


if __name__ == "__main__":
    main()
