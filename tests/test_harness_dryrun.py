from pathlib import Path

from precision_cliff.harness import run_sweep
from precision_cliff.regimes import ALL_REGIMES
from precision_cliff.report import export_comp_table, render_html, render_markdown
from precision_cliff.schema import load_records


def test_tiny_end_to_end_sweep_and_resume(tmp_path: Path):
    out = tmp_path / "sweep.jsonl"
    written = run_sweep(
        model_id="tiny",
        regimes=list(ALL_REGIMES),
        seq_lens=[32],
        batch_sizes=[2],
        lora_r=4,
        lora_alpha=8.0,
        warmup_steps=1,
        measure_steps=3,
        repeats=2,
        seed=42,
        out_path=out,
        resume=False,
        device_str="cpu",
    )
    assert len(written) == len(ALL_REGIMES)

    by_regime = {r.regime: r for r in load_records(out)}
    # Chunked CE must match eager BF16/FP32 reference tightly.
    assert abs(by_regime["bf16_chunked_ce"].loss_mean_rel_delta_pct) < 1e-3
    assert by_regime["bf16_chunked_ce"].grad_cosine_sim_min > 0.9999
    # Non-CUDA FP8/FP4 must never falsely claim native precision_mode.
    assert by_regime["fp8_frozen_base"].precision_mode == "emulated"
    assert by_regime["fp4_e2m1_adjoint"].precision_mode == "emulated"
    # Same batch digest across all regimes.
    digests = {r.batch_digest_sha256 for r in by_regime.values()}
    assert len(digests) == 1

    # Resume should skip all already-measured regimes.
    resumed = run_sweep(
        model_id="tiny",
        regimes=list(ALL_REGIMES),
        seq_lens=[32],
        batch_sizes=[2],
        lora_r=4,
        lora_alpha=8.0,
        warmup_steps=1,
        measure_steps=3,
        repeats=2,
        seed=42,
        out_path=out,
        resume=True,
        device_str="cpu",
    )
    assert len(resumed) == 0

    # Report generation sanity.
    md = render_markdown(list(by_regime.values()))
    html = render_html(list(by_regime.values()))
    comp_tbl = export_comp_table(list(by_regime.values()))
    assert "bf16_eager" in md and "fp4_e2m1_adjoint" in md
    assert "<table" in html
    assert len(comp_tbl["entries"]) == len(ALL_REGIMES)
