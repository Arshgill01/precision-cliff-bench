# precision-cliff-bench — Agent Operating Contract

## Mission
Empirically map the **throughput vs. numerical fidelity precision cliff** for 1B–3B LoRA SFT across real GPU architectures (`L4` SM89, `A100` SM80, `H100` SM90, `G4/Blackwell` SM100/120), producing:
1. A verified Day-0 precision-budget decision table pluggable into `comp-protocol` (`comp-kit`).
2. Reproducible per-regime measurements (`tok/s`, peak HBM, `step1_loss` Δ%, `loss_mean` Δ%, LoRA `grad_cosine_sim`, and roofline utilization %).

## Hard Invariants (Non-Negotiable)
1. **No fake native speedups.** Every run MUST record `precision_mode` (`native` | `emulated` | `mixed`) and `fallback_events`. If a GPU lacks hardware FP8/FP4 tensor cores (e.g., A100 SM80 for FP8, Hopper/Ada for NVFP4), emulation may record *numerical cliff metrics* (`loss`, `grad_cosine`) but MUST be explicitly tagged `emulated` and NEVER presented as native throughput.
2. **Strict fallback gate.** `PRECISION_CLIFF_STRICT_FALLBACK=1` (default in dev/tests) raises immediately on unexpected kernel fallbacks. `=0` logs a structured fallback event into the JSONL record so silent degradation is impossible.
3. **Identical data & seed parity.** Every regime in a sweep MUST verify identical `batch_digest_sha256` against the `bf16_eager` reference run before comparing loss or gradients.
4. **Gradient rotation gate.** Scalar loss parity (`<= 0.50%`) can hide rotated LoRA gradients. Every regime MUST log `grad_cosine_sim_min`, `grad_cosine_sim_mean`, and `grad_l2_rel_err` across all trainable LoRA parameters against `bf16_eager`.
5. **Local 8 GB MacBook Air safety.** NEVER run 1B–3B HF models, Docker builds, or heavy GPU emulation sweeps locally on macOS. Local Tier-0 checks run ONLY on the tiny offline transformer (`--model tiny`) and unit tests (`pytest`). All real model sweeps execute remotely on Google Colab via `colab` CLI (`google-colab-cli`).
6. **Crash-safe resumability.** Sweeps append one JSON object per completed `(regime, seq_len, batch_size)` cell to JSONL and skip already-completed keys on `--resume`. Every record carries `(git_sha, gpu_name, compute_cap, precision_mode, repeats, status)`.

## Lane Ownership
- **`lane/gpu-kernels-colab`**: `scripts/colab_bootstrap.py`, `scripts/run_colab.sh`, GPU kernel implementations in `src/precision_cliff/regimes.py`, real Colab sweeps into `results/`.
- **`lane/blind-audit-verifier`**: Score-blind numerical & fairness audit of `src/precision_cliff/{numerics.py,regimes.py,harness.py}`, adversarial tests in `tests/`, and `src/precision_cliff/verifier.py`. Do NOT optimize for speed numbers; audit correctness and guardrails.
- **`lane/report-and-comp-kit`**: `src/precision_cliff/report.py`, interactive HTML/SVG roofline & Pareto report, and `comp-kit` Day-0 precision table exporter.

## Tier-0 Verification Command
```bash
PYTHONPATH=src pytest -q
```
