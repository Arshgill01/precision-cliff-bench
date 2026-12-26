from __future__ import annotations

import json
from pathlib import Path
import re
import sys
import xml.etree.ElementTree as ET

import pytest

from precision_cliff.report import (
    compute_pareto_frontier,
    export_comp_table,
    main as report_main,
    map_to_comp_precision_regime,
    render_html,
    render_markdown,
)
from precision_cliff.schema import RunRecord, load_records

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "synthetic_multi_sku.jsonl"

COMP_KIT_VALID_PRECISION_REGIMES = {
    "bf16_exact",
    "fp16_exact",
    "fp32_exact",
    "exact_int",
    "mixed_fp8_fp4",
    "fp8_only",
    "quantized_custom",
    "n/a",
}


def _make_record(**overrides) -> RunRecord:
    base = dict(
        schema_version=1,
        timestamp_utc="2026-12-26T12:00:00+00:00",
        git_sha="abc1234",
        status="measured",
        model_id="Qwen/Qwen2.5-1.5B",
        regime="bf16_eager",
        precision_mode="native",
        gpu_name="NVIDIA H100 80GB HBM3",
        compute_cap="sm_90",
        device_type="cuda",
        seq_len=4096,
        batch_size=1,
        lora_r=32,
        warmup_steps=3,
        measure_steps=12,
        repeats=3,
        batch_digest_sha256="deadbeef" * 8,
        tok_s_median=40000.0,
        tok_s_p10=39000.0,
        tok_s_p90=41000.0,
        step_ms_median=102.4,
        peak_hbm_gib=19.0,
        roofline_tok_s=97185.4,
        roofline_util_pct=41.16,
        roofline_regime="compute-bound",
        step1_loss=2.40,
        loss_mean=2.30,
        step1_loss_rel_delta_pct=0.0,
        loss_mean_rel_delta_pct=0.0,
        grad_cosine_sim_mean=1.0,
        grad_cosine_sim_min=1.0,
        grad_l2_rel_err=0.0,
        within_budget=True,
        fallback_events=[],
        error_message=None,
        notes={"synthetic_fixture": True},
    )
    base.update(overrides)
    return RunRecord(**base)


def _extract_svgs(html_doc: str) -> list[str]:
    without_scripts = re.sub(r"<script\b[^>]*>.*?</script>", "", html_doc, flags=re.DOTALL)
    return re.findall(r"<svg\b[^>]*>.*?</svg>", without_scripts, flags=re.DOTALL)


def _extract_payload_json(html_doc: str) -> dict:
    m = re.search(
        r'<script id="pcb-data" type="application/json">(.*?)</script>',
        html_doc,
        flags=re.DOTALL,
    )
    assert m is not None, "Missing embedded pcb-data JSON payload"
    return json.loads(m.group(1))


def test_synthetic_multi_sku_fixture_structure():
    records = load_records(FIXTURE_PATH)
    assert len(records) == 36
    assert all(r.status == "measured" for r in records)
    assert all(r.notes.get("synthetic_fixture") is True for r in records)

    gpus = {r.gpu_name for r in records}
    assert gpus == {
        "NVIDIA L4",
        "NVIDIA A100-SXM4-80GB",
        "NVIDIA H100 80GB HBM3",
        "NVIDIA RTX PRO 6000 Blackwell",
    }


def test_export_comp_table_multi_sku_recommendations():
    records = load_records(FIXTURE_PATH)
    tbl = export_comp_table(records)

    assert tbl["schema_version"] == 2
    assert len(tbl["entries"]) == 36
    assert len(tbl["recommendations"]) == 6

    recs = {(r["gpu_sku"], r["shape"]): r for r in tbl["recommendations"]}

    # A100 SM80 lacks native FP8/FP4 -> bf16_chunked_ce MUST win, emulated FP8/FP4 excluded.
    a100 = recs[("A100", "4096x1")]
    assert a100["recommended_regime"] == "bf16_chunked_ce"
    assert a100["recommended_precision_mode"] == "native"
    assert a100["comp_precision_regime"] == "bf16_exact"
    assert set(a100["emulated_probes_excluded"]) == {
        "fp8_frozen_base",
        "fp8_base_act_int4",
        "fp4_e2m1_adjoint",
    }
    assert a100["speedup_vs_bf16"] == pytest.approx(21340.0 / 16240.0, rel=1e-3)
    assert a100["hbm_saved_gib"] == pytest.approx(18.92 - 13.98, abs=1e-3)

    # L4 SM89 has native FP8 -> fp8_base_act_int4 wins, emulated FP4 rejected for grad rotation.
    l4_4k = recs[("L4", "4096x1")]
    assert l4_4k["recommended_regime"] == "fp8_base_act_int4"
    assert l4_4k["comp_precision_regime"] == "quantized_custom"
    assert "fp4_e2m1_adjoint" in l4_4k["rotated_grad_regimes"]
    assert "fp4_e2m1_adjoint" in l4_4k["emulated_probes_excluded"]

    # H100 SM90 -> fp8_frozen_base wins at 4096x1, fp8_base_act_int4 wins at 8192x1.
    assert recs[("H100", "4096x1")]["recommended_regime"] == "fp8_frozen_base"
    assert recs[("H100", "4096x1")]["comp_precision_regime"] == "fp8_only"
    assert recs[("H100", "8192x1")]["recommended_regime"] == "fp8_base_act_int4"
    assert recs[("H100", "8192x1")]["hbm_saved_gib"] == pytest.approx(32.84 - 16.92, abs=1e-3)

    # G4 Blackwell SM120 -> native fp4_e2m1_adjoint hits precision cliff, so fp8_base_act_int4 wins.
    g4 = recs[("G4", "4096x1")]
    assert g4["recommended_regime"] == "fp8_base_act_int4"
    assert "fp4_e2m1_adjoint" in g4["cliff_regimes"]
    assert g4["emulated_probes_excluded"] == []

    # Every emitted comp_contract_snippet must satisfy comp-kit VALID_PRECISION_REGIMES & have no TODOs.
    for rec in tbl["recommendations"]:
        snip = rec["comp_contract_snippet"]
        assert snip is not None
        ver = snip["verifier"]
        assert ver["precision_regime"] in COMP_KIT_VALID_PRECISION_REGIMES
        assert "TODO" not in ver["precision_rationale"].upper()
        assert ver["tolerances"]["batch_digests_exact"] is True
        assert snip["numerics"]["min_grad_cos_sim"] == pytest.approx(0.990)

    # Emulated entries NEVER report a native speedup multiplier.
    for entry in tbl["entries"]:
        if entry["precision_mode"] == "emulated":
            assert entry["speedup_vs_bf16"] is None
        else:
            assert entry["speedup_vs_bf16"] is not None and entry["speedup_vs_bf16"] > 0


def test_emulated_probe_never_wins_even_if_artificially_fast():
    recs = [
        _make_record(regime="bf16_eager", precision_mode="native", tok_s_median=10000.0),
        _make_record(
            regime="fp8_frozen_base",
            precision_mode="emulated",
            tok_s_median=999999.0,
            loss_mean_rel_delta_pct=0.01,
            step1_loss_rel_delta_pct=0.01,
            grad_cosine_sim_min=0.9999,
            grad_l2_rel_err=0.001,
            within_budget=True,
        ),
    ]
    tbl = export_comp_table(recs)
    rec = tbl["recommendations"][0]
    assert rec["recommended_regime"] == "bf16_eager"
    assert rec["emulated_probes_excluded"] == ["fp8_frozen_base"]

    fp8_entry = next(e for e in tbl["entries"] if e["regime"] == "fp8_frozen_base")
    assert fp8_entry["speedup_vs_bf16"] is None

    frontier = compute_pareto_frontier(tbl["entries"], x_key="tok_s_median", y_metric="grad_cosine_sim_min")
    assert [e["regime"] for e in frontier] == ["bf16_eager"]


def test_batch_digest_mismatch_and_silent_grad_rotation_disqualify():
    recs = [
        _make_record(regime="bf16_eager", tok_s_median=20000.0),
        _make_record(
            regime="bf16_compiled",
            tok_s_median=35000.0,
            batch_digest_sha256="00000000" * 8,  # digest mismatch!
        ),
        _make_record(
            regime="fp8_frozen_base",
            tok_s_median=45000.0,
            step1_loss_rel_delta_pct=0.12,
            loss_mean_rel_delta_pct=0.14,  # passes <= 0.50%
            grad_cosine_sim_min=0.982,  # fails >= 0.990 (silent gradient rotation!)
            grad_l2_rel_err=0.08,
            within_budget=False,
        ),
        _make_record(
            regime="bf16_chunked_ce",
            tok_s_median=26000.0,
            loss_mean_rel_delta_pct=0.002,
            grad_cosine_sim_min=0.9999,
        ),
    ]
    tbl = export_comp_table(recs)
    rec = tbl["recommendations"][0]
    assert rec["recommended_regime"] == "bf16_chunked_ce"
    assert rec["rotated_grad_regimes"] == ["fp8_frozen_base"]

    by_reg = {e["regime"]: e for e in tbl["entries"]}
    assert by_reg["bf16_compiled"]["digest_parity_ok"] is False
    assert "digest_mismatch" in by_reg["bf16_compiled"]["budget_violations"]
    assert by_reg["fp8_frozen_base"]["silent_grad_rotation"] is True

    doc = render_html(recs)
    assert "DIGEST ERR" in doc
    assert "ROTATED" in doc


def test_unexpected_fallback_deprioritized_below_clean_candidate():
    recs = [
        _make_record(regime="bf16_eager", tok_s_median=20000.0),
        _make_record(
            regime="bf16_compiled",
            tok_s_median=32000.0,
            fallback_events=[{"kind": "compile_fallback", "reason": "boom", "expected": "false"}],
        ),
        _make_record(regime="bf16_chunked_ce", tok_s_median=28000.0),
    ]
    tbl = export_comp_table(recs)
    assert tbl["recommendations"][0]["recommended_regime"] == "bf16_chunked_ce"


def test_compute_pareto_frontier_both_axes():
    entries = [
        {"regime": "r_slow_exact", "precision_mode": "native", "tok_s_median": 100.0, "grad_cosine_sim_min": 1.000, "loss_mean_rel_delta_pct": 0.0},
        {"regime": "r_dom", "precision_mode": "native", "tok_s_median": 140.0, "grad_cosine_sim_min": 0.992, "loss_mean_rel_delta_pct": 0.30},
        {"regime": "r_mid", "precision_mode": "native", "tok_s_median": 160.0, "grad_cosine_sim_min": 0.996, "loss_mean_rel_delta_pct": 0.12},
        {"regime": "r_fast", "precision_mode": "mixed", "tok_s_median": 210.0, "grad_cosine_sim_min": 0.991, "loss_mean_rel_delta_pct": 0.25},
        {"regime": "r_emul", "precision_mode": "emulated", "tok_s_median": 500.0, "grad_cosine_sim_min": 1.000, "loss_mean_rel_delta_pct": 0.0},
    ]

    f_cos = compute_pareto_frontier(entries, x_key="tok_s_median", y_metric="grad_cosine_sim_min")
    assert [e["regime"] for e in f_cos] == ["r_slow_exact", "r_mid", "r_fast"]

    f_loss = compute_pareto_frontier(entries, x_key="tok_s_median", y_metric="abs_loss_delta_pct")
    assert [e["regime"] for e in f_loss] == ["r_slow_exact", "r_mid", "r_fast"]


def test_render_html_valid_svg_no_cdn_and_emulated_separation():
    records = load_records(FIXTURE_PATH)
    doc = render_html(records)

    # Zero external CDN dependencies (only W3C SVG XML namespace URL is permitted).
    external_refs = re.findall(r'(?:src|href)=["\']https?://', doc, flags=re.IGNORECASE)
    assert external_refs == []

    # Valid inline SVGs (Roofline + Pareto).
    svgs = _extract_svgs(doc)
    assert len(svgs) == 2
    for svg_xml in svgs:
        root = ET.fromstring(svg_xml)
        assert root.tag.endswith("svg")

    # Visual separation of emulated probes and fallback/synthetic labels.
    assert "pcb-emul-hatch" in svgs[0]
    assert "EMULATED NUMERICS PROBES" in svgs[0]
    assert "PRECISION BUDGET ZONE" in svgs[1]
    assert "n/a (emul)" in doc
    assert "SYNTHETIC FIXTURE" in doc
    assert "fb-details" in doc

    # Filter controls and embedded JSON payload expose all 4 SKUs and 3 shapes.
    assert 'id="f-gpu"' in doc and 'id="f-model"' in doc and 'id="f-shape"' in doc
    payload = _extract_payload_json(doc)
    assert len(payload["entries"]) == 36
    assert len(payload["recommendations"]) == 6


def test_render_html_escapes_adversarial_strings_without_breaking_svg_or_script():
    evil = '</script><img src=x onerror=alert(1)> & "quotes" \'single\''
    recs = [
        _make_record(
            gpu_name=f"NVIDIA L4 {evil}",
            model_id=f"org/model-{evil}",
            regime="bf16_eager",
            fallback_events=[{"kind": f"k<{evil}>", "reason": evil, "expected": "true"}],
        ),
        _make_record(
            gpu_name=f"NVIDIA L4 {evil}",
            model_id=f"org/model-{evil}",
            regime="fp4_e2m1_adjoint",
            precision_mode="emulated",
            status="error",
            error_message=evil,
        ),
    ]
    doc = render_html(recs)

    # Must not allow breaking out of the JSON script tag.
    assert "</script><img" not in doc
    payload = _extract_payload_json(doc)
    assert payload["entries"][0]["gpu_name"] == f"NVIDIA L4 {evil}"

    # Every inline SVG must still parse as strict XML.
    svgs = _extract_svgs(doc)
    assert len(svgs) == 2
    for svg_xml in svgs:
        ET.fromstring(svg_xml)


def test_empty_and_no_roofline_edge_cases():
    empty_html = render_html([])
    for svg_xml in _extract_svgs(empty_html):
        ET.fromstring(svg_xml)
    assert export_comp_table([])["recommendations"] == []

    cpu_rec = _make_record(
        gpu_name="CPU",
        compute_cap="cpu",
        device_type="cpu",
        peak_hbm_gib=0.0,
        roofline_tok_s=None,
        roofline_util_pct=None,
        roofline_regime=None,
    )
    cpu_html = render_html([cpu_rec])
    for svg_xml in _extract_svgs(cpu_html):
        ET.fromstring(svg_xml)
    md = render_markdown([cpu_rec])
    assert "bf16_eager" in md
    assert map_to_comp_precision_regime("custom_fp8_weird") == "fp8_only"
    assert map_to_comp_precision_regime("custom_int4_weird") == "quantized_custom"


def test_cli_generates_md_html_and_comp_table(tmp_path: Path, monkeypatch):
    md_out = tmp_path / "out.md"
    html_out = tmp_path / "out.html"
    comp_out = tmp_path / "comp.json"

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "precision_cliff.report",
            str(FIXTURE_PATH),
            "--md",
            str(md_out),
            "--html",
            str(html_out),
            "--comp-table",
            str(comp_out),
        ],
    )
    report_main()

    assert md_out.exists() and "bf16_eager" in md_out.read_text(encoding="utf-8")
    assert html_out.exists() and len(_extract_svgs(html_out.read_text(encoding="utf-8"))) == 2
    comp_data = json.loads(comp_out.read_text(encoding="utf-8"))
    assert len(comp_data["recommendations"]) == 6


def test_unanchored_oom_unlock_never_labeled_pass():
    recs = [
        _make_record(
            regime="bf16_eager",
            seq_len=8192,
            status="error",
            precision_mode="unknown",
            tok_s_median=0.0,
            peak_hbm_gib=0.0,
            error_message="CUDA OOM",
        ),
        _make_record(
            regime="fp8_base_act_int4",
            seq_len=8192,
            precision_mode="mixed",
            tok_s_median=2880.1,
            peak_hbm_gib=14.28,
            step1_loss_rel_delta_pct=None,
            loss_mean_rel_delta_pct=None,
            grad_cosine_sim_min=None,
            grad_cosine_sim_mean=None,
            grad_l2_rel_err=None,
            within_budget=None,
        ),
    ]
    tbl = export_comp_table(recs)
    assert tbl["recommendations"][0]["recommended_regime"] is None
    assert tbl["entries"][0]["unanchored"] is True
    assert tbl["entries"][0]["effective_within_budget"] is False
    md = render_markdown(recs)
    assert "UNANCHORED" in md
    assert "| PASS |" not in md
