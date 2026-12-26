# Phase 0 numerical and fairness audit

## Publication decision

Run the verifier on each sweep before publishing it. Use a fresh file per GPU and
configuration. Keep failed sweeps for cliff analysis. A single failed cell gives
the whole file a nonzero exit status, even if the producer marked the cell as a
known failure. A pass covers only the submitted cells.

```bash
PYTHONPATH=src python3 -m precision_cliff.verifier results/sweep.jsonl --contract contract/phase0_contract.json
```

A two-step CPU probe exposed the blind spot. With tiny, seed 1337, length 8,
batch 1, rank 8 and alpha 16, the emulated FP8 + INT4 cell had −0.0376% mean loss
drift. Minimum cosine was 0.9972 on step 1 and **0.9211 on step 2**. The verifier
rejected step 2 against the 0.990 floor. These are numerical observations from
PyTorch 2.4.1 on CPU. They give no evidence of GPU throughput.

## Findings and corrections

| Area | Evidence and correction |
|---|---|
| INT4 saves | The old branch rounded the forward input. With nonzero B, a CPU probe observed a maximum output change of 0.8484. It also perturbed dB on step 1 and differentiated through rounding. The adapter now computes A(x) normally, saves a quantized copy of x for dA, and keeps dB and dX on their original paths. The frozen projection no longer saves an unused activation. The copy is dequantized in working precision, so this is a noise model with no packed-storage claim. |
| Frozen projections | Native FP8 uses tensorwise scales. Its backward previously used rowwise weight scales. The weight reconstruction now matches the forward scale convention. The rowwise emulator remains a distinct numerical approximation. The E2M1 probe shares the FP8 forward and uses a software E2M1 weight adjoint for dX. Its global norm rescaling and FP32 scales differ from hardware NVFP4. |
| Block quantization | Flattening before padding mixed neighboring rows on short tails. Both quantizers now pad each row separately. E2M1 midpoint ties use the even code. A separate CE-gradient stress test checks two dominant opposite-sign spikes and row independence. |
| Gradient coverage | Zero-initialized B masks dA rotation on step 1. The harness snapshots every trainable gradient before each of the first two updates, checks all B tensors have changed from zero before update 2 and requires a nonzero A gradient. Missing parameters, changed shapes and nonfinite gradients fail. FP64 reductions avoid treating small nonzero vectors as zero. |
| Loss and masking | Partial masking already used the correct global valid-token denominator. Tests include a fully ignored chunk, a causal shift across two sequences and FP32 loss and gradient comparisons. With no valid targets the policy is differentiable zero for both hidden and head weights, including before Liger dispatch. This explicitly differs from undefined mean CE on an empty set. |
| CE memory | Saved-tensor hooks showed PyTorch retained vocabulary-sized chunks through backward. Non-reentrant checkpointing now recomputes each fallback chunk. This adds work and bounds retained logits. The optional Liger path still needs device validation. |
| Fallbacks | Strict mode now defaults on. An attempted native GEMM returning no result, including misalignment, raises. Setting `PRECISION_CLIFF_STRICT_FALLBACK=0` records deduplicated failures. Unsupported hardware and missing optional Liger imports are expected events. Runtime Liger failures and an incompatible HF chunked head trigger the unexpected fallback policy. |
| Labels | CPU and MPS controls use FP32 and are marked emulated. CUDA BF16 requires SM80+. Native FP8 forward with a dequantized backward is mixed. Failed FP8 GEMMs and all current E2M1 adjoints are emulated. Mixed and emulated rows have no native roofline attribution. The T4 BF16 simulator uses an FP16 proxy and now marks it nonnative. L40S and unidentified Blackwell names no longer inherit L4 or G4 estimates. |
| Timing | Lazy compilation starts in the untimed numerical pass, followed by warmup. Each repeat measures zeroing, loss, backward and the optimizer step on the selected CUDA stream. Transfers and best-effort L2 eviction precede the start event. Peak allocated bytes now reset after eviction for each repeat, excluding compilation and the eviction buffer. The largest measured peak is reported. Inclusive interpolation fixes the two-repeat p90 that could fall below the median. |
| Fairness | The harness reseeds model creation, uses training mode, rehashes actual measurement batches and checks shapes before running. It compares against the eager digest before calculating differences. A complete resumed group skips all work. A partial resume rebuilds the eager gradients. The verifier checks appended rows against the persisted anchor. |

## Record and gate semantics

Schema v1 retains its top-level fields. The verifier requires the full serialized
record with unique keys, measured status, valid device metadata, positive CUDA
peak allocation, ordered timing quantiles and a structured fallback list. It
requires one eager anchor per (model ID, sequence length, batch size), rejects
duplicate regimes and checks digest, device, revision, rank, warmup, step and
repeat parity. The anchor has exactly zero loss deltas and L2 error, with unit
cosines. Both loss deltas are recomputed from unrounded losses and gated by
absolute magnitude. The current contract permits 0.50% for each.

The `notes` object adds `seed`, `lora_alpha`, `lr`, `step2_lora_B_nonzero` and
`gradient_steps`. The latter is an ordered pair of step 1 and step 2 objects,
each containing `grad_cosine_sim_min`, `grad_cosine_sim_mean`, `grad_l2_rel_err`
and `num_params_compared`. Counts must match the anchor and each other. The
cosine minimum is per tensor. Relative L2 uses the concatenated gradients.
Each step independently needs minimum cosine ≥ 0.990 and relative L2 ≤ 0.15.
The top-level values are the worst minimum, average of means and worst L2 over
the two steps. The verifier checks these summaries and the budget flag.
Older logs without both steps require a new sweep.

## Limits and GPU follow-up

- The verifier checks internal consistency. It cannot recover gradients or
  authenticate execution from summaries. The existing archive runner omits
  Git metadata and may emit `nogit`. That sentinel is accepted for compatibility
  and gives no revision provenance. Preserve the source revision alongside
  archived results. The smoke script also specifies 2048 where the contract
  lists 4096. The gate checks budgets and group parity, not profile coverage.
- On Colab, check native dispatch and Liger loss and gradient parity, inspect
  graph breaks or recompiles, and confirm event ordering and eviction on each
  SKU. The eviction write uses twice the exposed cache size or a 64 MiB minimum.
  Eviction is best effort. Allocated bytes exclude non-PyTorch allocations.
  The simulator approximates dense projections, omitting grouped-query savings,
  attention cost, optimizer traffic and adapter work.
- Compilation covers the loss function. Optimizer settings differ by regime.
  A timing difference cannot be attributed solely to compilation or precision.
  No HF models, GPU kernels, GPU sweeps or remote jobs were run in this audit.
