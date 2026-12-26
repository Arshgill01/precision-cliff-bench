# Lane 2 execution plan

Goal: verify numerical fidelity and honest precision labels before publishing a sweep.
Use CPU tensors and the tiny offline model only. Keep GPU kernels, Colab scripts and
report generation in their owning lanes.

1. [x] Read the contract, source and tests. Reproduce forward leakage, silent FP8
   fallback and incomplete gradient comparisons with small CPU tensors.
2. [x] Test and repair saved activation semantics, fallback tracking, CE masking,
   gradient comparisons, timing and roofline attribution.
3. [x] Record step 1 and post-update step 2 evidence, preserving RunRecord v1
   through notes. Check digests and sweep parity against the eager anchor.
4. [x] Build a deterministic publication CLI. Test real tiny logs and adversarial
   mutations, including threshold, provenance and device contradictions.
5. [x] Document findings and residual GPU-only checks. Run the targeted suite,
   CLI pass/fail smoke checks and PYTHONPATH=src pytest -v. Inspect diff and commit.

Acceptance: valid tiny controls pass, dishonest or out-of-budget records fail
with actionable diagnostics, and the existing sweep, resume and report tests pass.
