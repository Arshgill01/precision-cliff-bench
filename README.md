# precision-cliff-bench

Empirical **Precision-Budget & Roofline Lab** for LoRA SFT. Maps exact throughput (`tok/s`), HBM footprint, roofline utilization, `step1_loss` / `loss_mean` drift, and LoRA gradient cosine similarity across BF16, FP8, compressed activation saves, chunked linear cross-entropy, and NVFP4/E2M1 adjoints.

Built directly from the lessons in `halo-learnings` (where BF16 self-censoring capped speed at `2.03x` while FP8/NVFP4 regimes inside a `±0.50%` loss budget reached `3.47–4.73x`).

## Precision Regimes

| Regime | Frozen Base Weights | Activations / Head CE | Optimizer | Primary Question |
|---|---|---|---|---|
| `bf16_eager` | BF16 (`nn.Linear`) | Standard BF16 + PyTorch CE | AdamW | Bit-exact anchor (`0.00%` drift) |
| `bf16_compiled` | BF16 (`torch.compile`) | Standard BF16 + PyTorch CE | Fused AdamW | Graph/launch gains at zero precision risk |
| `bf16_chunked_ce` | BF16 | Chunked linear CE (Liger / Triton / chunked) | Fused AdamW | HBM drop & max-seq unlock at `0.00%` drift |
| `fp8_frozen_base` | FP8 tensorwise forward (`_scaled_mm` SM89+), dequantized backward | BF16 + Chunked CE | Fused AdamW | Mixed precision vs. LoRA grad cosine |
| `fp8_base_act_int4` | FP8 frozen base | Block-32 INT4 saved LoRA inputs + Chunked CE | Fused AdamW | Saved-input rounding impact on dA |
| `fp4_e2m1_adjoint` | FP8 fwd + E2M1 `1x16` block-scaled bwd adjoint | Compressed saves + Chunked CE | Fused AdamW | Software adjoint probe on every GPU |

## Quick Start

### 1. Local `$0` Tier-0 Verification (8 GB Mac Safe)
```bash
PYTHONPATH=src pytest -q
PYTHONPATH=src python3 -m precision_cliff.roofline --gpu H100 --model qwen2.5-1.5b
PYTHONPATH=src python3 -m precision_cliff.harness --model tiny --steps 5 --out results/tier0_dryrun.jsonl
PYTHONPATH=src python3 -m precision_cliff.report results/tier0_dryrun.jsonl --html results/tier0_report.html
```

### 2. Connect Google Colab Ultra Account & Run GPU Sweep
```bash
# Authenticate once with the Google account holding your AI Ultra compute units:
colab usage

# Run smoke or full sweep on Colab GPU (H100, A100, G4, or L4):
./scripts/run_colab.sh --gpu H100 --model Qwen/Qwen2.5-1.5B --profile smoke
```

### 3. Verify a sweep before publication

```bash
PYTHONPATH=src python3 -m precision_cliff.verifier results/sweep.jsonl --contract contract/phase0_contract.json
```

Use the actual JSONL path from the sweep. Every submitted cell must pass both
loss and gradient budgets. The verifier rejects legacy one-step logs and reports
the first failure. See the [audit report](docs/AUDIT_REPORT.md) for the two-step
record format, precision labels and GPU validation limits.
