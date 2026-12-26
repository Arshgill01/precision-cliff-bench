# `comp-protocol` (`comp-kit`) Day-0 Integration Guide

`precision-cliff-bench` bridges empirical low-precision LoRA SFT sweeps directly into `comp-kit` Phase-0 contracts (`.comp/contract.json`) and Tier-1 numerics gates (`comp check-numerics`).

The goal is twofold:
1. **Prevent Day-0 BF16 self-censorship** by quantifying the fastest native/mixed precision regime inside the verifier precision budget (`<= 0.50%` loss drift, `>= 0.990` min LoRA gradient cosine, `<= 0.15` grad L2 error).
2. **Prevent silent precision cliffs and fake speedups** by enforcing batch-digest parity, flagging rotated gradients hidden under scalar loss parity, and strictly excluding `emulated` software probes from winning hardware recommendations.

---

## Day-0 Workflow

```bash
# 1. $0 local roofline sanity check (Mac-safe)
PYTHONPATH=src python3 -m precision_cliff.roofline --gpu H100 --model qwen2.5-1.5b --tokens 1024 4096 8192

# 2. Run remote GPU sweep on target SKU (Colab / cloud)
./scripts/run_colab.sh --gpu H100 --model Qwen/Qwen2.5-1.5B --profile smoke

# 3. Export interactive HTML/SVG report + comp-kit Day-0 decision table
#    (accepts one or multiple sweep JSONL files across GPU SKUs)
PYTHONPATH=src python3 -m precision_cliff.report results/*.jsonl \
  --html results/precision_cliff_report.html \
  --comp-table results/comp_day0_table.json

# 4. Copy the target slice's `comp_contract_snippet` into `.comp/contract.json`
#    in your competition repository, then validate and sign Phase-0:
comp contract validate --allow-draft
comp contract sign
```

---

## Schema Bridge: `--comp-table` → `.comp/contract.json`

`export_comp_table()` outputs `schema_version: 2` containing:
- `precision_budget`: active numerical thresholds loaded from `contract/phase0_contract.json` (or `--contract`).
- `recommendations`: one Day-0 decision object per `(gpu_name, model_id, shape)` slice.
- `entries`: every deduplicated `status="measured"` cell with enriched speedups, HBM deltas, budget violations, digest parity, and structured `fallback_events`.

### Exact Field Mapping

| `comp_day0_table.json` (`recommendations[i]`) | `.comp/contract.json` target field | Notes |
|---|---|---|
| `comp_contract_snippet.target_gpu_sku` | `target_gpu_sku` | Canonical SKU key from `detect_gpu_key()` (`L4`, `A100`, `H100`, `G4`, `B200`, …) |
| `comp_contract_snippet.verifier.precision_regime` | `verifier.precision_regime` | Validated against `compkit.contract.VALID_PRECISION_REGIMES` |
| `comp_contract_snippet.verifier.precision_rationale` | `verifier.precision_rationale` | Non-TODO empirical justification citing measured `tok/s`, speedup vs `bf16_eager`, HBM saved, fidelity metrics, excluded emulated probes, and rejected cliff regimes |
| `comp_contract_snippet.verifier.tolerances` | `verifier.tolerances` | Carries `step1_loss_max_rel_delta_pct`, `loss_mean_max_rel_delta_pct`, and `batch_digests_exact: true` |
| `comp_contract_snippet.numerics.min_grad_cos_sim` | `numerics.min_grad_cos_sim` | Floor enforced by `comp check-numerics` (`0.990` default from `phase0_contract.json`) |
| `comp_contract_snippet.numerics.median_grad_cos_sim` | `numerics.median_grad_cos_sim` | Median floor enforced by `comp check-numerics` (`max(0.99, min_grad_cos_sim)`) |

### Regime Mapping to `compkit.contract.VALID_PRECISION_REGIMES`

`comp-kit` validates `verifier.precision_regime` strictly against:
`("bf16_exact", "fp16_exact", "fp32_exact", "exact_int", "mixed_fp8_fp4", "fp8_only", "quantized_custom", "n/a")`.

`map_to_comp_precision_regime()` translates `precision-cliff-bench` regime IDs cleanly:

| `precision-cliff-bench` regime | `comp-kit` `verifier.precision_regime` | Rationale |
|---|---|---|
| `bf16_eager`, `bf16_compiled`, `bf16_chunked_ce` | `bf16_exact` | Bit-exact / near-exact BF16 base weights & activations |
| `fp8_frozen_base` | `fp8_only` | Native SM89+ FP8 frozen base linear projections with BF16 LoRA & chunked CE |
| `fp8_base_act_int4` | `quantized_custom` | FP8 frozen base combined with Block-32 symmetric INT4 activation compression |
| `fp4_e2m1_adjoint` | `mixed_fp8_fp4` | FP8 forward + NVFP4 E2M1 `1x16` block-scaled backward adjoint |

---

## Winner Selection & Non-Negotiable Guardrails

For each `(gpu_name, model_id, shape)` slice, `export_comp_table()` enforces every Hard Invariant from `AGENTS.md`:

1. **No fake native speedups:** Records with `precision_mode == "emulated"` NEVER receive a `speedup_vs_bf16` multiplier (`null`), NEVER enter the native Pareto frontier, and are strictly excluded from winning recommendations (e.g., on Ampere `A100` SM80 where FP8 lacks hardware tensor cores, `bf16_chunked_ce` wins over emulated `fp8_frozen_base`).
2. **Identical data & seed parity:** When `require_identical_batch_digest` is enabled, any candidate whose `batch_digest_sha256` disagrees with the slice's `bf16_eager` baseline is flagged `digest_mismatch` and disqualified.
3. **Gradient rotation gate:** Passing scalar loss drift (`<= 0.50%`) is necessary but insufficient. Any regime with `grad_cosine_sim_min < 0.990` (or `grad_l2_rel_err > 0.15`) is rejected and tagged `silent_grad_rotation: true` when loss alone looked safe.
4. **Unexpected fallback exclusion:** Among passing `native` / `mixed` candidates, runs with `unexpected_fallback_count == 0` are strictly preferred so silently degraded kernels cannot win a Day-0 recommendation.
5. **Deterministic tie-breaking:** Winner maximizes `tok_s_median`, breaking exact ties by lower `peak_hbm_gib`, then higher `grad_cosine_sim_min`.

---

## Example: Merging a Recommendation into `.comp/contract.json`

Excerpt from `results/comp_day0_table.json`:

```json
{
  "gpu_name": "NVIDIA H100 80GB HBM3",
  "gpu_sku": "H100",
  "model_id": "Qwen/Qwen2.5-1.5B",
  "shape": "8192x1",
  "recommended_regime": "fp8_base_act_int4",
  "recommended_precision_mode": "mixed",
  "speedup_vs_bf16": 1.8806,
  "hbm_saved_gib": 15.92,
  "hbm_saved_pct": 48.48,
  "comp_contract_snippet": {
    "target_gpu_sku": "H100",
    "verifier": {
      "precision_regime": "quantized_custom",
      "precision_rationale": "Selected fp8_base_act_int4 (mixed -> comp-kit 'quantized_custom') on NVIDIA H100 80GB HBM3 (sm_90) for Qwen/Qwen2.5-1.5B @ 8192x1: 1.88x vs bf16_eager (83140.0 vs 44210.0 tok/s, 46.3% roofline); saves 15.92 GiB HBM (48.5%); within budget (|dLoss|=0.290% <= 0.50%, grad_cos_min=0.99210 >= 0.990, grad_l2=0.0710 <= 0.15); excluded non-native emulated probes: fp4_e2m1_adjoint; rejected precision-cliff regimes: fp4_e2m1_adjoint.",
      "tolerances": {
        "step1_loss_max_rel_delta_pct": 0.5,
        "loss_mean_max_rel_delta_pct": 0.5,
        "batch_digests_exact": true
      }
    },
    "numerics": {
      "min_grad_cos_sim": 0.99,
      "median_grad_cos_sim": 0.99
    }
  }
}
```

Apply the snippet into `.comp/contract.json` (preserving your competition's `competition_name`, `mode`, `tracks`, `rubric`, `verifier.source_file`, `budget`, and `checks`), then verify:

```bash
comp contract validate --allow-draft
comp contract sign
```

During Phase-1 builder lanes, every new low-precision kernel modification can then be gated against the same gradient-rotation threshold via:

```bash
comp check-numerics --grad-json path/to/grad_cos_report.json
```
