"""Report generator: JSONL sweep results -> Markdown, comp-kit Day-0 table, and editorial HTML/SVG."""

from __future__ import annotations

import argparse
from collections import defaultdict
import html
import json
import math
from pathlib import Path
from typing import Any

from precision_cliff.roofline import GPUS, detect_gpu_key
from precision_cliff.schema import RunRecord, load_records

DEFAULT_PRECISION_BUDGET: dict[str, Any] = {
    "step1_loss_max_rel_delta_pct": 0.50,
    "loss_mean_max_rel_delta_pct": 0.50,
    "grad_cosine_sim_min": 0.990,
    "grad_l2_rel_err_max": 0.15,
    "require_identical_batch_digest": True,
}

# Maps precision-cliff-bench regimes to comp-kit's VALID_PRECISION_REGIMES.
COMP_PRECISION_REGIME_MAP: dict[str, str] = {
    "bf16_eager": "bf16_exact",
    "bf16_compiled": "bf16_exact",
    "bf16_chunked_ce": "bf16_exact",
    "fp8_frozen_base": "fp8_only",
    "fp8_base_act_int4": "quantized_custom",
    "fp4_e2m1_adjoint": "mixed_fp8_fp4",
}

_REGIME_ORDER: dict[str, int] = {
    "bf16_eager": 0,
    "bf16_compiled": 1,
    "bf16_chunked_ce": 2,
    "fp8_frozen_base": 3,
    "fp8_base_act_int4": 4,
    "fp4_e2m1_adjoint": 5,
}


def map_to_comp_precision_regime(regime: str) -> str:
    """Map a precision-cliff-bench regime onto comp-kit's VALID_PRECISION_REGIMES."""
    if regime in COMP_PRECISION_REGIME_MAP:
        return COMP_PRECISION_REGIME_MAP[regime]
    low = regime.lower()
    if low.startswith("bf16"):
        return "bf16_exact"
    if low.startswith("fp16"):
        return "fp16_exact"
    if low.startswith("fp32"):
        return "fp32_exact"
    if "fp4" in low or "e2m1" in low:
        return "mixed_fp8_fp4"
    if "fp8" in low and "int4" not in low:
        return "fp8_only"
    return "quantized_custom"


def load_precision_budget(
    *,
    contract_path: Path | None = None,
    budget: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Resolve active precision budget from defaults -> phase0_contract.json -> explicit overrides."""
    resolved = dict(DEFAULT_PRECISION_BUDGET)
    candidate_path = contract_path
    if candidate_path is None:
        default_path = Path(__file__).resolve().parents[2] / "contract" / "phase0_contract.json"
        if default_path.exists():
            candidate_path = default_path
    if candidate_path is not None and candidate_path.exists():
        data = json.loads(candidate_path.read_text(encoding="utf-8"))
        pb = data.get("precision_budget")
        if isinstance(pb, dict):
            resolved.update(pb)
    if budget:
        resolved.update(budget)
    return resolved


def _is_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def _safe_json_for_script(obj: Any) -> str:
    """Serialize JSON safe for embedding inside an HTML <script> tag."""
    raw = json.dumps(obj, separators=(",", ":"), sort_keys=False)
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _regime_sort_key(regime: str) -> tuple[int, str]:
    return (_REGIME_ORDER.get(regime, 99), regime)


def _evaluate_records(
    records: list[RunRecord],
    budget: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Deduplicate, verify parity/budget, compute speedups & recommendations.

    Returns (entries, recommendations, non_measured).
    """
    dedup_measured: dict[tuple[str, str, str, str], RunRecord] = {}
    non_measured: list[dict[str, Any]] = []

    for r in records:
        if r.status != "measured":
            non_measured.append(
                {
                    "gpu_name": r.gpu_name,
                    "compute_cap": r.compute_cap,
                    "model_id": r.model_id,
                    "shape": f"{r.seq_len}x{r.batch_size}",
                    "regime": r.regime,
                    "precision_mode": r.precision_mode,
                    "status": r.status,
                    "error_message": r.error_message,
                    "fallback_events": list(r.fallback_events),
                }
            )
            continue
        shape = f"{r.seq_len}x{r.batch_size}"
        dedup_measured[(r.gpu_name, r.model_id, shape, r.regime)] = r

    grouped: dict[tuple[str, str, str], list[RunRecord]] = defaultdict(list)
    for (gpu_name, model_id, shape, _regime), rec in dedup_measured.items():
        grouped[(gpu_name, model_id, shape)].append(rec)

    step1_cap = float(budget["step1_loss_max_rel_delta_pct"])
    mean_cap = float(budget["loss_mean_max_rel_delta_pct"])
    cos_min_req = float(budget["grad_cosine_sim_min"])
    l2_max_req = float(budget["grad_l2_rel_err_max"])
    require_digest = bool(budget.get("require_identical_batch_digest", True))

    all_entries: list[dict[str, Any]] = []
    recommendations: list[dict[str, Any]] = []

    sorted_groups = sorted(
        grouped.items(),
        key=lambda kv: (kv[0][0], kv[0][1], kv[1][0].seq_len, kv[1][0].batch_size),
    )

    for (gpu_name, model_id, shape), group_recs in sorted_groups:
        group_recs.sort(key=lambda r: _regime_sort_key(r.regime))
        baseline = next((r for r in group_recs if r.regime == "bf16_eager"), None)
        gpu_sku = detect_gpu_key(gpu_name) or gpu_name
        gpu_spec = GPUS.get(gpu_sku)
        gpu_hbm_gib = gpu_spec.hbm_gib if gpu_spec is not None else None

        slice_entries: list[dict[str, Any]] = []
        for r in group_recs:
            digest_ok = True
            if require_digest and baseline is not None:
                digest_ok = bool(r.batch_digest_sha256) and (
                    r.batch_digest_sha256 == baseline.batch_digest_sha256
                )

            unanchored = (baseline is None and r.regime != "bf16_eager") or (
                r.within_budget is None
                and not _is_finite(r.grad_cosine_sim_min)
                and not _is_finite(r.loss_mean_rel_delta_pct)
            )
            violations: list[str] = []
            if unanchored:
                violations.append("unanchored")
            if not digest_ok:
                violations.append("digest_mismatch")
            if _is_finite(r.step1_loss_rel_delta_pct) and abs(float(r.step1_loss_rel_delta_pct)) > step1_cap:
                violations.append("step1_loss_drift")
            if _is_finite(r.loss_mean_rel_delta_pct) and abs(float(r.loss_mean_rel_delta_pct)) > mean_cap:
                violations.append("loss_mean_drift")
            if _is_finite(r.grad_cosine_sim_min) and float(r.grad_cosine_sim_min) < cos_min_req:
                violations.append("grad_rotation")
            if _is_finite(r.grad_l2_rel_err) and float(r.grad_l2_rel_err) > l2_max_req:
                violations.append("grad_l2_err")
            if r.within_budget is False and not violations:
                violations.append("harness_budget_fail")

            effective_within_budget = len(violations) == 0
            loss_ok = ("step1_loss_drift" not in violations) and ("loss_mean_drift" not in violations)
            silent_grad_rotation = ("grad_rotation" in violations) and loss_ok

            fallbacks = [dict(ev) for ev in r.fallback_events]
            unexpected_fallbacks = sum(
                1 for ev in fallbacks if str(ev.get("expected", "true")).lower() == "false"
            )
            is_emulated = r.precision_mode == "emulated"
            is_throughput_eligible = r.precision_mode in ("native", "mixed")

            speedup_vs_bf16: float | None = None
            if is_throughput_eligible and baseline is not None and baseline.tok_s_median > 0:
                speedup_vs_bf16 = round(r.tok_s_median / baseline.tok_s_median, 4)

            hbm_saved_gib: float | None = None
            hbm_saved_pct: float | None = None
            if baseline is not None:
                hbm_saved_gib = round(baseline.peak_hbm_gib - r.peak_hbm_gib, 4)
                if baseline.peak_hbm_gib > 0:
                    hbm_saved_pct = round((hbm_saved_gib / baseline.peak_hbm_gib) * 100.0, 2)

            roofline_util_pct = r.roofline_util_pct
            if roofline_util_pct is None and r.roofline_tok_s and r.roofline_tok_s > 0:
                roofline_util_pct = round((r.tok_s_median / r.roofline_tok_s) * 100.0, 2)

            entry = {
                "gpu_name": r.gpu_name,
                "gpu_sku": gpu_sku,
                "gpu_hbm_gib": gpu_hbm_gib,
                "compute_cap": r.compute_cap,
                "device_type": r.device_type,
                "model_id": r.model_id,
                "shape": shape,
                "seq_len": r.seq_len,
                "batch_size": r.batch_size,
                "lora_r": r.lora_r,
                "regime": r.regime,
                "precision_mode": r.precision_mode,
                "is_emulated": is_emulated,
                "is_throughput_eligible": is_throughput_eligible,
                "tok_s_median": r.tok_s_median,
                "tok_s_p10": r.tok_s_p10,
                "tok_s_p90": r.tok_s_p90,
                "step_ms_median": r.step_ms_median,
                "speedup_vs_bf16": speedup_vs_bf16,
                "peak_hbm_gib": r.peak_hbm_gib,
                "hbm_saved_gib": hbm_saved_gib,
                "hbm_saved_pct": hbm_saved_pct,
                "roofline_tok_s": r.roofline_tok_s,
                "roofline_util_pct": roofline_util_pct,
                "roofline_regime": r.roofline_regime,
                "step1_loss": r.step1_loss,
                "loss_mean": r.loss_mean,
                "step1_loss_rel_delta_pct": r.step1_loss_rel_delta_pct,
                "loss_mean_rel_delta_pct": r.loss_mean_rel_delta_pct,
                "grad_cosine_sim_mean": r.grad_cosine_sim_mean,
                "grad_cosine_sim_min": r.grad_cosine_sim_min,
                "grad_l2_rel_err": r.grad_l2_rel_err,
                "within_budget": r.within_budget,
                "unanchored": unanchored,
                "effective_within_budget": effective_within_budget,
                "budget_violations": violations,
                "silent_grad_rotation": silent_grad_rotation,
                "batch_digest_sha256": r.batch_digest_sha256,
                "digest_parity_ok": digest_ok,
                "fallback_count": len(fallbacks),
                "unexpected_fallback_count": unexpected_fallbacks,
                "fallback_events": fallbacks,
                "is_recommended": False,
                "is_synthetic": bool(r.notes.get("synthetic_fixture")),
                "git_sha": r.git_sha,
                "repeats": r.repeats,
                "measure_steps": r.measure_steps,
            }
            slice_entries.append(entry)

        # Winner selection: STRICTLY native/mixed, inside budget, prefer 0 unexpected fallbacks.
        clean_candidates = [
            e
            for e in slice_entries
            if e["effective_within_budget"]
            and e["is_throughput_eligible"]
            and e["unexpected_fallback_count"] == 0
        ]
        candidates = clean_candidates or [
            e
            for e in slice_entries
            if e["effective_within_budget"] and e["is_throughput_eligible"]
        ]

        winner: dict[str, Any] | None = None
        if candidates:
            winner = max(
                candidates,
                key=lambda e: (
                    float(e["tok_s_median"]),
                    -float(e["peak_hbm_gib"]),
                    float(e["grad_cosine_sim_min"]) if _is_finite(e["grad_cosine_sim_min"]) else -1.0,
                    -_REGIME_ORDER.get(e["regime"], 99),
                ),
            )
            winner["is_recommended"] = True

        emulated_excluded = [e["regime"] for e in slice_entries if e["is_emulated"]]
        cliff_regimes = [
            e["regime"]
            for e in slice_entries
            if not e["effective_within_budget"] and not e["unanchored"]
        ]
        rotated_regimes = [e["regime"] for e in slice_entries if e["silent_grad_rotation"]]

        rec_obj = _build_recommendation(
            gpu_name=gpu_name,
            gpu_sku=gpu_sku,
            model_id=model_id,
            shape=shape,
            baseline=baseline,
            winner=winner,
            slice_entries=slice_entries,
            emulated_excluded=emulated_excluded,
            cliff_regimes=cliff_regimes,
            rotated_regimes=rotated_regimes,
            budget=budget,
        )
        recommendations.append(rec_obj)
        all_entries.extend(slice_entries)

    return all_entries, recommendations, non_measured


def _build_recommendation(
    *,
    gpu_name: str,
    gpu_sku: str,
    model_id: str,
    shape: str,
    baseline: RunRecord | None,
    winner: dict[str, Any] | None,
    slice_entries: list[dict[str, Any]],
    emulated_excluded: list[str],
    cliff_regimes: list[str],
    rotated_regimes: list[str],
    budget: dict[str, Any],
) -> dict[str, Any]:
    ref = winner or slice_entries[0]
    compute_cap = ref["compute_cap"]
    seq_len = ref["seq_len"]
    batch_size = ref["batch_size"]
    lora_r = ref["lora_r"]
    git_sha = ref["git_sha"]

    if winner is None:
        rationale = (
            f"No native/mixed regime passed the precision budget on {gpu_name} ({compute_cap}) "
            f"for {model_id} @ {shape}; cliff regimes: {', '.join(cliff_regimes) or 'none'}; "
            f"excluded emulated probes: {', '.join(emulated_excluded) or 'none'}."
        )
        return {
            "gpu_name": gpu_name,
            "gpu_sku": gpu_sku,
            "compute_cap": compute_cap,
            "model_id": model_id,
            "shape": shape,
            "seq_len": seq_len,
            "batch_size": batch_size,
            "lora_r": lora_r,
            "baseline_regime": baseline.regime if baseline else None,
            "baseline_tok_s": baseline.tok_s_median if baseline else None,
            "baseline_peak_hbm_gib": baseline.peak_hbm_gib if baseline else None,
            "recommended_regime": None,
            "recommended_precision_mode": None,
            "comp_precision_regime": None,
            "precision_rationale": rationale,
            "recommended_tok_s": None,
            "recommended_peak_hbm_gib": None,
            "speedup_vs_bf16": None,
            "hbm_saved_gib": None,
            "hbm_saved_pct": None,
            "roofline_tok_s": None,
            "roofline_util_pct": None,
            "loss_mean_rel_delta_pct": None,
            "step1_loss_rel_delta_pct": None,
            "grad_cosine_sim_min": None,
            "grad_cosine_sim_mean": None,
            "grad_l2_rel_err": None,
            "batch_digest_sha256": baseline.batch_digest_sha256 if baseline else ref["batch_digest_sha256"],
            "digest_parity_verified": False,
            "fallback_count": None,
            "unexpected_fallback_count": None,
            "cliff_regimes": cliff_regimes,
            "rotated_grad_regimes": rotated_regimes,
            "emulated_probes_excluded": emulated_excluded,
            "comp_contract_snippet": None,
            "is_synthetic": any(e["is_synthetic"] for e in slice_entries),
            "git_sha": git_sha,
        }

    comp_regime = map_to_comp_precision_regime(winner["regime"])
    parts: list[str] = [
        f"Selected {winner['regime']} ({winner['precision_mode']} -> comp-kit '{comp_regime}') "
        f"on {gpu_name} ({compute_cap}) for {model_id} @ {shape}:"
    ]
    if winner["speedup_vs_bf16"] is not None and baseline is not None:
        roof_txt = (
            f", {winner['roofline_util_pct']:.1f}% roofline"
            if winner["roofline_util_pct"] is not None
            else ""
        )
        parts.append(
            f"{winner['speedup_vs_bf16']:.2f}x vs bf16_eager "
            f"({winner['tok_s_median']:.1f} vs {baseline.tok_s_median:.1f} tok/s{roof_txt})"
        )
    else:
        parts.append(f"{winner['tok_s_median']:.1f} tok/s")

    if winner["hbm_saved_gib"] is not None and baseline is not None and baseline.peak_hbm_gib > 0:
        if winner["hbm_saved_gib"] >= 0:
            parts.append(
                f"saves {winner['hbm_saved_gib']:.2f} GiB HBM ({winner['hbm_saved_pct']:.1f}%)"
            )
        else:
            parts.append(f"uses {abs(winner['hbm_saved_gib']):.2f} GiB more HBM than bf16_eager")

    fidelity_bits: list[str] = []
    if _is_finite(winner["loss_mean_rel_delta_pct"]):
        fidelity_bits.append(
            f"|dLoss|={abs(float(winner['loss_mean_rel_delta_pct'])):.3f}% <= {budget['loss_mean_max_rel_delta_pct']:.2f}%"
        )
    if _is_finite(winner["grad_cosine_sim_min"]):
        fidelity_bits.append(
            f"grad_cos_min={float(winner['grad_cosine_sim_min']):.5f} >= {budget['grad_cosine_sim_min']:.3f}"
        )
    if _is_finite(winner["grad_l2_rel_err"]):
        fidelity_bits.append(
            f"grad_l2={float(winner['grad_l2_rel_err']):.4f} <= {budget['grad_l2_rel_err_max']:.2f}"
        )
    if fidelity_bits:
        parts.append(f"within budget ({', '.join(fidelity_bits)})")

    if emulated_excluded:
        parts.append(f"excluded non-native emulated probes: {', '.join(emulated_excluded)}")
    if cliff_regimes:
        parts.append(f"rejected precision-cliff regimes: {', '.join(cliff_regimes)}")
    if winner["unexpected_fallback_count"] > 0:
        parts.append(f"WARNING: {winner['unexpected_fallback_count']} unexpected fallback(s) logged")

    rationale = "; ".join(parts) + "."
    min_cos_gate = float(budget["grad_cosine_sim_min"])
    med_cos_gate = max(0.99, min_cos_gate)

    comp_snippet = {
        "target_gpu_sku": gpu_sku,
        "verifier": {
            "precision_regime": comp_regime,
            "precision_rationale": rationale,
            "tolerances": {
                "step1_loss_max_rel_delta_pct": float(budget["step1_loss_max_rel_delta_pct"]),
                "loss_mean_max_rel_delta_pct": float(budget["loss_mean_max_rel_delta_pct"]),
                "batch_digests_exact": bool(budget.get("require_identical_batch_digest", True)),
            },
        },
        "numerics": {
            "min_grad_cos_sim": round(min_cos_gate, 4),
            "median_grad_cos_sim": round(med_cos_gate, 4),
        },
    }

    return {
        "gpu_name": gpu_name,
        "gpu_sku": gpu_sku,
        "compute_cap": compute_cap,
        "model_id": model_id,
        "shape": shape,
        "seq_len": seq_len,
        "batch_size": batch_size,
        "lora_r": lora_r,
        "baseline_regime": baseline.regime if baseline else None,
        "baseline_tok_s": baseline.tok_s_median if baseline else None,
        "baseline_peak_hbm_gib": baseline.peak_hbm_gib if baseline else None,
        "recommended_regime": winner["regime"],
        "recommended_precision_mode": winner["precision_mode"],
        "comp_precision_regime": comp_regime,
        "precision_rationale": rationale,
        "recommended_tok_s": winner["tok_s_median"],
        "recommended_peak_hbm_gib": winner["peak_hbm_gib"],
        "speedup_vs_bf16": winner["speedup_vs_bf16"],
        "hbm_saved_gib": winner["hbm_saved_gib"],
        "hbm_saved_pct": winner["hbm_saved_pct"],
        "roofline_tok_s": winner["roofline_tok_s"],
        "roofline_util_pct": winner["roofline_util_pct"],
        "loss_mean_rel_delta_pct": winner["loss_mean_rel_delta_pct"],
        "step1_loss_rel_delta_pct": winner["step1_loss_rel_delta_pct"],
        "grad_cosine_sim_min": winner["grad_cosine_sim_min"],
        "grad_cosine_sim_mean": winner["grad_cosine_sim_mean"],
        "grad_l2_rel_err": winner["grad_l2_rel_err"],
        "batch_digest_sha256": winner["batch_digest_sha256"],
        "digest_parity_verified": bool(winner["digest_parity_ok"] and baseline is not None),
        "fallback_count": winner["fallback_count"],
        "unexpected_fallback_count": winner["unexpected_fallback_count"],
        "cliff_regimes": cliff_regimes,
        "rotated_grad_regimes": rotated_regimes,
        "emulated_probes_excluded": emulated_excluded,
        "comp_contract_snippet": comp_snippet,
        "is_synthetic": any(e["is_synthetic"] for e in slice_entries),
        "git_sha": git_sha,
    }


def compute_pareto_frontier(
    entries: list[dict[str, Any]],
    *,
    x_key: str = "tok_s_median",
    y_metric: str = "grad_cosine_sim_min",
) -> list[dict[str, Any]]:
    """Compute non-dominated hardware throughput Pareto frontier (excludes emulated probes).

    - y_metric='grad_cosine_sim_min': maximize x, maximize y.
    - y_metric='abs_loss_delta_pct': maximize x, minimize abs(loss_mean_rel_delta_pct).
    """
    pts: list[tuple[float, float, dict[str, Any]]] = []
    for e in entries:
        if e.get("precision_mode") == "emulated" or e.get("is_emulated"):
            continue
        x_val = e.get(x_key)
        if not _is_finite(x_val):
            continue
        if y_metric == "grad_cosine_sim_min":
            y_val = e.get("grad_cosine_sim_min")
            if not _is_finite(y_val):
                continue
            pts.append((float(x_val), float(y_val), e))
        elif y_metric == "abs_loss_delta_pct":
            y_val = e.get("loss_mean_rel_delta_pct")
            if not _is_finite(y_val):
                continue
            pts.append((float(x_val), abs(float(y_val)), e))
        else:
            raise ValueError(f"Unsupported y_metric: {y_metric}")

    maximize_y = y_metric == "grad_cosine_sim_min"
    frontier: list[tuple[float, float, dict[str, Any]]] = []
    for i, (xi, yi, ei) in enumerate(pts):
        dominated = False
        for j, (xj, yj, _ej) in enumerate(pts):
            if i == j:
                continue
            if maximize_y:
                if xj >= xi and yj >= yi and (xj > xi or yj > yi):
                    dominated = True
                    break
            else:
                if xj >= xi and yj <= yi and (xj > xi or yj < yi):
                    dominated = True
                    break
        if not dominated:
            frontier.append((xi, yi, ei))

    frontier.sort(key=lambda item: (item[0], -item[1] if maximize_y else item[1], item[2].get("regime", "")))
    return [item[2] for item in frontier]


def render_markdown(
    records: list[RunRecord],
    *,
    budget: dict[str, Any] | None = None,
    contract_path: Path | None = None,
) -> str:
    active_budget = load_precision_budget(contract_path=contract_path, budget=budget)
    entries, _recs, _non = _evaluate_records(records, active_budget)
    lines = [
        "| Regime | Mode | Shape | tok/s | Roofline % | HBM (GiB) | ΔLoss % | Grad Cos Min | Budget |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for e in entries:
        util = f"{e['roofline_util_pct']:.1f}%" if e["roofline_util_pct"] is not None else "—"
        if e["is_emulated"] and e["roofline_util_pct"] is not None:
            util = f"emul ({e['roofline_util_pct']:.1f}%)"
        dl = (
            f"{e['loss_mean_rel_delta_pct']:+.4f}%"
            if _is_finite(e["loss_mean_rel_delta_pct"])
            else "—"
        )
        gc = (
            f"{e['grad_cosine_sim_min']:.5f}"
            if _is_finite(e["grad_cosine_sim_min"])
            else "—"
        )
        ok = (
            "UNANCHORED"
            if e.get("unanchored")
            else ("PASS" if e["effective_within_budget"] else "CLIFF")
        )
        lines.append(
            f"| `{e['regime']}` | `{e['precision_mode']}` | `{e['shape']}` "
            f"| {e['tok_s_median']:.1f} | {util} | {e['peak_hbm_gib']:.2f} | {dl} | {gc} | {ok} |"
        )
    return "\n".join(lines) + "\n"


def export_comp_table(
    records: list[RunRecord],
    *,
    budget: dict[str, Any] | None = None,
    contract_path: Path | None = None,
) -> dict[str, Any]:
    """Export Day-0 precision-budget decision table consumable by comp-kit Phase-0 contracts."""
    active_budget = load_precision_budget(contract_path=contract_path, budget=budget)
    entries, recommendations, _non_measured = _evaluate_records(records, active_budget)
    return {
        "schema_version": 2,
        "generated_by": "precision-cliff-bench",
        "precision_budget": active_budget,
        "recommendations": recommendations,
        "entries": entries,
    }


def _fmt_tok(v: float) -> str:
    if v >= 10000:
        return f"{v:,.0f}"
    return f"{v:,.1f}"


def _render_roofline_svg(slice_entries: list[dict[str, Any]]) -> str:
    """Server-side render valid inline SVG for Actual vs. Theoretical Roofline chart."""
    w = 920
    left_pad = 196
    right_pad = 216
    plot_w = w - left_pad - right_pad
    top_pad = 38
    row_h = 34
    sep_h = 34

    hw_rows = [e for e in slice_entries if not e["is_emulated"]]
    emul_rows = [e for e in slice_entries if e["is_emulated"]]

    if not slice_entries:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 120" width="100%" '
            f'role="img" aria-label="Actual vs Theoretical Roofline Chart">'
            f'<rect x="0" y="0" width="{w}" height="120" fill="#111419"/>'
            f'<text x="{w // 2}" y="66" text-anchor="middle" fill="#8b95a5" '
            f'font-family="ui-monospace,monospace" font-size="12">No measured runs for current filter.</text>'
            f"</svg>"
        )

    max_val = 1.0
    for e in slice_entries:
        max_val = max(max_val, float(e["tok_s_median"]), float(e["tok_s_p90"]))
        if _is_finite(e["roofline_tok_s"]):
            max_val = max(max_val, float(e["roofline_tok_s"]))
    x_max = max_val * 1.08

    body_h = len(hw_rows) * row_h
    if emul_rows:
        body_h += sep_h + len(emul_rows) * row_h
    h = max(140, top_pad + body_h + 36)

    def sx(val: float) -> float:
        return left_pad + (max(0.0, val) / x_max) * plot_w

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'class="pcb-svg" role="img" aria-label="Actual vs Theoretical Roofline Throughput">',
        "<defs>",
        '<pattern id="pcb-emul-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">',
        '<rect width="8" height="8" fill="#181510"/>',
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#f59e0b" stroke-width="2" stroke-opacity="0.55"/>',
        "</pattern>",
        "</defs>",
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#111419"/>',
    ]

    # Column headers
    parts.append(
        f'<text x="12" y="20" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10" letter-spacing="0.06em">REGIME / MODE</text>'
    )
    parts.append(
        f'<text x="{left_pad}" y="20" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10" letter-spacing="0.06em">MEASURED TOK/S VS ROOFLINE CEILING</text>'
    )
    parts.append(
        f'<text x="{w - 134}" y="20" text-anchor="end" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">MEASURED</text>'
    )
    parts.append(
        f'<text x="{w - 64}" y="20" text-anchor="end" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">CEILING</text>'
    )
    parts.append(
        f'<text x="{w - 10}" y="20" text-anchor="end" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">UTIL</text>'
    )
    parts.append(f'<line x1="0" y1="28" x2="{w}" y2="28" stroke="#232833" stroke-width="1"/>')

    # Vertical gridlines
    grid_bottom = h - 24
    for i in range(5):
        frac = i / 4.0
        gx = left_pad + frac * plot_w
        tick_val = x_max * frac
        parts.append(
            f'<line x1="{gx:.1f}" y1="29" x2="{gx:.1f}" y2="{grid_bottom}" stroke="#1c212b" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{gx:.1f}" y="{h - 8}" text-anchor="middle" fill="#6f7a8c" '
            f'font-family="ui-monospace,monospace" font-size="10">{_esc(_fmt_tok(tick_val))}</text>'
        )

    def append_row(e: dict[str, Any], y_top: float, emulated_section: bool) -> None:
        cy = y_top + row_h / 2.0
        bar_y = y_top + 8
        bar_h = 16
        roof = e["roofline_tok_s"]
        tok = float(e["tok_s_median"])
        p10 = float(e["tok_s_p10"])
        p90 = float(e["tok_s_p90"])

        # Regime label + mode micro-tag
        dot_color = "#34d399" if e["effective_within_budget"] else "#f87171"
        if emulated_section:
            dot_color = "#f59e0b" if e["effective_within_budget"] else "#f87171"

        parts.append(
            f'<g class="pcb-hover-target" data-regime="{_esc(e["regime"])}" data-gpu="{_esc(e["gpu_name"])}" '
            f'data-shape="{_esc(e["shape"])}" data-model="{_esc(e["model_id"])}">'
        )
        parts.append(
            f'<rect x="0" y="{y_top:.1f}" width="{w}" height="{row_h}" fill="transparent"/>'
        )
        parts.append(f'<circle cx="14" cy="{cy:.1f}" r="3.2" fill="{dot_color}"/>')
        label_fill = "#e6eaf0" if not emulated_section else "#c4a875"
        parts.append(
            f'<text x="24" y="{cy - 1:.1f}" fill="{label_fill}" font-family="ui-monospace,monospace" '
            f'font-size="11.5" font-weight="{"600" if e["is_recommended"] else "400"}">{_esc(e["regime"])}</text>'
        )
        sub_txt = e["precision_mode"].upper()
        if e["is_recommended"]:
            sub_txt += " · WINNER"
        elif e["silent_grad_rotation"]:
            sub_txt += " · GRAD ROT"
        elif not e["effective_within_budget"]:
            sub_txt += " · CLIFF"
        sub_fill = (
            "#34d399"
            if e["is_recommended"]
            else ("#f59e0b" if emulated_section else ("#f87171" if not e["effective_within_budget"] else "#7b879a"))
        )
        parts.append(
            f'<text x="24" y="{cy + 11:.1f}" fill="{sub_fill}" font-family="ui-monospace,monospace" '
            f'font-size="9" letter-spacing="0.04em">{_esc(sub_txt)}</text>'
        )

        # Roofline track bar (background theoretical ceiling)
        if _is_finite(roof) and float(roof) > 0:
            rx_end = sx(float(roof))
            parts.append(
                f'<rect x="{left_pad}" y="{bar_y - 2:.1f}" width="{max(1.0, rx_end - left_pad):.1f}" '
                f'height="{bar_h + 4}" rx="2" fill="#19202b" stroke="#283244" stroke-width="1"/>'
            )
            parts.append(
                f'<line x1="{rx_end:.1f}" y1="{bar_y - 4:.1f}" x2="{rx_end:.1f}" y2="{bar_y + bar_h + 4:.1f}" '
                f'stroke="#64748b" stroke-width="1.8"/>'
            )

        # Measured bar (solid for hardware native/mixed, hollow amber hatch for emulated)
        bw = max(2.0, sx(tok) - left_pad)
        if emulated_section:
            parts.append(
                f'<rect x="{left_pad}" y="{bar_y:.1f}" width="{bw:.1f}" height="{bar_h}" rx="2" '
                f'fill="url(#pcb-emul-hatch)" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="3,2"/>'
            )
        else:
            if not e["effective_within_budget"]:
                bar_fill = "#f87171"
            elif e["is_recommended"]:
                bar_fill = "#34d399"
            elif e["precision_mode"] == "mixed":
                bar_fill = "#60a5fa"
            else:
                bar_fill = "#38bdf8"
            parts.append(
                f'<rect x="{left_pad}" y="{bar_y:.1f}" width="{bw:.1f}" height="{bar_h}" rx="2" fill="{bar_fill}"/>'
            )
            # p10-p90 whisker
            if p90 > p10:
                x10 = sx(p10)
                x90 = sx(p90)
                parts.append(
                    f'<line x1="{x10:.1f}" y1="{cy:.1f}" x2="{x90:.1f}" y2="{cy:.1f}" stroke="#e6eaf0" stroke-width="1.2" stroke-opacity="0.85"/>'
                )
                parts.append(
                    f'<line x1="{x10:.1f}" y1="{cy - 3:.1f}" x2="{x10:.1f}" y2="{cy + 3:.1f}" stroke="#e6eaf0" stroke-width="1.2"/>'
                )
                parts.append(
                    f'<line x1="{x90:.1f}" y1="{cy - 3:.1f}" x2="{x90:.1f}" y2="{cy + 3:.1f}" stroke="#e6eaf0" stroke-width="1.2"/>'
                )

        # Right-hand numeric columns
        tok_str = _fmt_tok(tok)
        roof_str = _fmt_tok(float(roof)) if _is_finite(roof) else "—"
        if emulated_section:
            util_str = "EMUL"
            util_fill = "#f59e0b"
        elif _is_finite(e["roofline_util_pct"]):
            util_str = f"{float(e['roofline_util_pct']):.1f}%"
            util_fill = "#34d399" if e["is_recommended"] else "#cbd5e1"
        else:
            util_str = "—"
            util_fill = "#6f7a8c"

        parts.append(
            f'<text x="{w - 134}" y="{cy + 4:.1f}" text-anchor="end" fill="{label_fill}" '
            f'font-family="ui-monospace,monospace" font-size="11.5">{_esc(tok_str)}</text>'
        )
        parts.append(
            f'<text x="{w - 64}" y="{cy + 4:.1f}" text-anchor="end" fill="#8b95a5" '
            f'font-family="ui-monospace,monospace" font-size="11">{_esc(roof_str)}</text>'
        )
        parts.append(
            f'<text x="{w - 10}" y="{cy + 4:.1f}" text-anchor="end" fill="{util_fill}" '
            f'font-family="ui-monospace,monospace" font-size="11" font-weight="600">{_esc(util_str)}</text>'
        )
        parts.append("</g>")

    y_cur = float(top_pad)
    for e in hw_rows:
        append_row(e, y_cur, emulated_section=False)
        y_cur += row_h

    if emul_rows:
        sep_y = y_cur + 6
        parts.append(
            f'<rect x="0" y="{sep_y:.1f}" width="{w}" height="22" fill="#1a1610"/>'
        )
        parts.append(
            f'<line x1="0" y1="{sep_y:.1f}" x2="{w}" y2="{sep_y:.1f}" stroke="#f59e0b" stroke-width="1" stroke-dasharray="4,3" stroke-opacity="0.65"/>'
        )
        parts.append(
            f'<text x="12" y="{sep_y + 14.5:.1f}" fill="#f59e0b" font-family="ui-monospace,monospace" '
            f'font-size="9.5" font-weight="600" letter-spacing="0.06em">'
            f"EMULATED NUMERICS PROBES — SOFTWARE EMULATION ONLY (NOT NATIVE THROUGHPUT / EXCLUDED FROM WINNERS)"
            f"</text>"
        )
        y_cur += sep_h
        for e in emul_rows:
            append_row(e, y_cur, emulated_section=True)
            y_cur += row_h

    parts.append("</svg>")
    return "".join(parts)


def _render_pareto_svg(
    slice_entries: list[dict[str, Any]],
    budget: dict[str, Any],
    *,
    x_mode: str = "tok_s",
    y_mode: str = "grad_cos",
) -> str:
    """Server-side render valid inline SVG for Precision-Cliff Pareto Frontier scatter plot."""
    w = 920
    h = 370
    ml, mr, mt, mb = 74, 34, 34, 52
    pw = w - ml - mr
    ph = h - mt - mb

    x_key = "speedup_vs_bf16" if x_mode == "speedup" else "tok_s_median"
    y_metric = "abs_loss_delta_pct" if y_mode == "loss_delta" else "grad_cosine_sim_min"
    cos_thresh = float(budget["grad_cosine_sim_min"])
    loss_thresh = float(budget["loss_mean_max_rel_delta_pct"])

    plottable: list[tuple[float, float, dict[str, Any]]] = []
    for e in slice_entries:
        # In speedup mode, emulated entries have speedup_vs_bf16=None; keep them off X-speedup
        # axis so they never fake a speedup multiplier, while in tok_s mode plot them as hollow probes.
        xv = e.get(x_key)
        yv = (
            abs(float(e["loss_mean_rel_delta_pct"]))
            if y_mode == "loss_delta" and _is_finite(e.get("loss_mean_rel_delta_pct"))
            else (float(e["grad_cosine_sim_min"]) if y_mode == "grad_cos" and _is_finite(e.get("grad_cosine_sim_min")) else None)
        )
        if _is_finite(xv) and _is_finite(yv):
            plottable.append((float(xv), float(yv), e))

    if not plottable:
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} 160" width="100%" '
            f'role="img" aria-label="Precision-Cliff Pareto Frontier">'
            f'<rect x="0" y="0" width="{w}" height="160" fill="#111419"/>'
            f'<text x="{w // 2}" y="84" text-anchor="middle" fill="#8b95a5" '
            f'font-family="ui-monospace,monospace" font-size="12">No comparable fidelity points for current filter.</text>'
            f"</svg>"
        )

    xs = [p[0] for p in plottable]
    ys = [p[1] for p in plottable]

    if x_mode == "speedup":
        x_min = min(0.85, min(xs) * 0.92)
        x_max = max(1.25, max(xs) * 1.12)
    else:
        x_min = 0.0
        x_max = max(xs) * 1.14 if max(xs) > 0 else 1.0
    if x_max <= x_min:
        x_max = x_min + 1.0

    if y_mode == "grad_cos":
        y_low = min(min(ys), cos_thresh)
        span = max(0.015, 1.0 - y_low)
        y_min = max(0.0, y_low - span * 0.22)
        y_max = 1.0025
    else:
        y_min = 0.0
        y_max = max(max(ys) * 1.22, loss_thresh * 1.65, 0.75)

    def sx(v: float) -> float:
        return ml + ((v - x_min) / (x_max - x_min)) * pw

    def sy(v: float) -> float:
        return mt + (1.0 - (v - y_min) / (y_max - y_min)) * ph

    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="100%" '
        f'class="pcb-svg" role="img" aria-label="Precision-Cliff Pareto Frontier">',
        f'<rect x="0" y="0" width="{w}" height="{h}" fill="#111419"/>',
        f'<rect x="{ml}" y="{mt}" width="{pw}" height="{ph}" fill="#0d1015" stroke="#232833" stroke-width="1"/>',
    ]

    # Budget zone shading + dashed boundary line
    if y_mode == "grad_cos":
        by = sy(cos_thresh)
        zone_h = max(0.0, by - mt)
        parts.append(
            f'<rect x="{ml + 1}" y="{mt + 1}" width="{pw - 2}" height="{max(0.0, zone_h - 1):.1f}" '
            f'fill="#34d399" fill-opacity="0.08"/>'
        )
        parts.append(
            f'<line x1="{ml}" y1="{by:.1f}" x2="{ml + pw}" y2="{by:.1f}" '
            f'stroke="#34d399" stroke-width="1.3" stroke-dasharray="5,4"/>'
        )
        parts.append(
            f'<text x="{ml + pw - 8}" y="{max(mt + 14, by - 6):.1f}" text-anchor="end" fill="#34d399" '
            f'font-family="ui-monospace,monospace" font-size="10" font-weight="600">'
            f"PRECISION BUDGET ZONE (grad_cos_min &gt;= {cos_thresh:.3f} &amp; |ΔLoss| &lt;= {loss_thresh:.2f}%)</text>"
        )
    else:
        by = sy(loss_thresh)
        zone_h = max(0.0, (mt + ph) - by)
        parts.append(
            f'<rect x="{ml + 1}" y="{by:.1f}" width="{pw - 2}" height="{max(0.0, zone_h - 1):.1f}" '
            f'fill="#34d399" fill-opacity="0.08"/>'
        )
        parts.append(
            f'<line x1="{ml}" y1="{by:.1f}" x2="{ml + pw}" y2="{by:.1f}" '
            f'stroke="#34d399" stroke-width="1.3" stroke-dasharray="5,4"/>'
        )
        parts.append(
            f'<text x="{ml + pw - 8}" y="{max(mt + 14, by - 6):.1f}" text-anchor="end" fill="#34d399" '
            f'font-family="ui-monospace,monospace" font-size="10" font-weight="600">'
            f"PRECISION BUDGET ZONE (|ΔLoss| &lt;= {loss_thresh:.2f}% &amp; grad_cos_min &gt;= {cos_thresh:.3f})</text>"
        )

    # Gridlines & axis ticks
    for i in range(6):
        f = i / 5.0
        xv = x_min + f * (x_max - x_min)
        gx = sx(xv)
        parts.append(f'<line x1="{gx:.1f}" y1="{mt}" x2="{gx:.1f}" y2="{mt + ph}" stroke="#1b2029" stroke-width="1"/>')
        xlbl = f"{xv:.2f}x" if x_mode == "speedup" else _fmt_tok(xv)
        parts.append(
            f'<text x="{gx:.1f}" y="{mt + ph + 18}" text-anchor="middle" fill="#7b879a" '
            f'font-family="ui-monospace,monospace" font-size="10">{_esc(xlbl)}</text>'
        )

    for i in range(5):
        f = i / 4.0
        yv = y_min + f * (y_max - y_min)
        gy = sy(yv)
        parts.append(f'<line x1="{ml}" y1="{gy:.1f}" x2="{ml + pw}" y2="{gy:.1f}" stroke="#1b2029" stroke-width="1"/>')
        ylbl = f"{yv:.4f}" if y_mode == "grad_cos" else f"{yv:.2f}%"
        parts.append(
            f'<text x="{ml - 8}" y="{gy + 3.5:.1f}" text-anchor="end" fill="#7b879a" '
            f'font-family="ui-monospace,monospace" font-size="10">{_esc(ylbl)}</text>'
        )

    # Reference 1.0x vertical line in speedup mode
    if x_mode == "speedup" and x_min <= 1.0 <= x_max:
        rx = sx(1.0)
        parts.append(
            f'<line x1="{rx:.1f}" y1="{mt}" x2="{rx:.1f}" y2="{mt + ph}" stroke="#475569" stroke-width="1" stroke-dasharray="3,3"/>'
        )

    # Native/mixed Pareto frontier polyline (strictly excludes emulated runs)
    frontier = compute_pareto_frontier(slice_entries, x_key=x_key, y_metric=y_metric)
    if len(frontier) >= 2:
        pts_str = " ".join(
            f"{sx(float(e[x_key])):.1f},{sy(abs(float(e['loss_mean_rel_delta_pct'])) if y_mode == 'loss_delta' else float(e['grad_cosine_sim_min'])):.1f}"
            for e in frontier
        )
        parts.append(
            f'<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-opacity="0.75" '
            f'stroke-dasharray="6,3" points="{pts_str}"/>'
        )

    # Direct labels with simple vertical collision avoidance
    placed_labels: list[tuple[float, float]] = []
    # Sort so winners & rightmost points place cleanly first
    plottable.sort(key=lambda item: (-item[0], item[1]))

    for xv, yv, e in plottable:
        px = sx(xv)
        py = sy(yv)
        is_emul = e["is_emulated"]
        is_pass = e["effective_within_budget"]
        is_win = e["is_recommended"]

        parts.append(
            f'<g class="pcb-hover-target" data-regime="{_esc(e["regime"])}" data-gpu="{_esc(e["gpu_name"])}" '
            f'data-shape="{_esc(e["shape"])}" data-model="{_esc(e["model_id"])}">'
        )

        if is_emul:
            # Hollow amber-outlined triangle — unmistakably non-native probe
            tri = f"{px:.1f},{py - 6.5:.1f} {px - 6.2:.1f},{py + 5.0:.1f} {px + 6.2:.1f},{py + 5.0:.1f}"
            stroke_col = "#f59e0b" if is_pass else "#f87171"
            parts.append(
                f'<polygon points="{tri}" fill="#0d1015" stroke="{stroke_col}" stroke-width="2"/>'
            )
        elif e["precision_mode"] == "mixed":
            fill_col = "#34d399" if is_win else ("#60a5fa" if is_pass else "#f87171")
            dia = f"{px:.1f},{py - 6.5:.1f} {px + 6.5:.1f},{py:.1f} {px:.1f},{py + 6.5:.1f} {px - 6.5:.1f},{py:.1f}"
            if is_win:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="10.5" fill="none" stroke="#34d399" stroke-width="1.4" stroke-opacity="0.65"/>')
            parts.append(f'<polygon points="{dia}" fill="{fill_col}" stroke="#0b0d10" stroke-width="1.2"/>')
        else:
            fill_col = "#34d399" if is_win else ("#38bdf8" if is_pass else "#f87171")
            if is_win:
                parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="10.5" fill="none" stroke="#34d399" stroke-width="1.4" stroke-opacity="0.65"/>')
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.5" fill="{fill_col}" stroke="#0b0d10" stroke-width="1.2"/>')

        if e["silent_grad_rotation"]:
            parts.append(
                f'<circle cx="{px:.1f}" cy="{py:.1f}" r="9.5" fill="none" stroke="#f87171" stroke-width="1.2" stroke-dasharray="2,2"/>'
            )

        # Label placement with overlap nudging
        anchor = "end" if px > (ml + pw - 135) else "start"
        lx = px - 11 if anchor == "end" else px + 11
        ly = py + 3.5
        for ox, oy in placed_labels:
            if abs(lx - ox) < 110 and abs(ly - oy) < 13:
                ly = oy + 14 if ly + 14 < mt + ph - 6 else oy - 14
        placed_labels.append((lx, ly))

        tag = e["regime"]
        if is_emul:
            tag += " [emul]"
        elif e["silent_grad_rotation"]:
            tag += " [rot]"
        lbl_col = "#f59e0b" if is_emul else ("#f87171" if not is_pass else ("#34d399" if is_win else "#cbd5e1"))
        parts.append(
            f'<text x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" fill="{lbl_col}" '
            f'font-family="ui-monospace,monospace" font-size="10">{_esc(tag)}</text>'
        )
        parts.append("</g>")

    # Axis titles
    x_title = "SPEEDUP VS BF16_EAGER (×)" if x_mode == "speedup" else "THROUGHPUT (TOK/S MEDIAN)"
    y_title = "GRAD COSINE SIM MIN" if y_mode == "grad_cos" else "|MEAN ΔLOSS %|"
    parts.append(
        f'<text x="{ml + pw / 2:.1f}" y="{h - 10}" text-anchor="middle" fill="#8b95a5" '
        f'font-family="ui-monospace,monospace" font-size="10.5" letter-spacing="0.06em">{_esc(x_title)}</text>'
    )
    parts.append(
        f'<text x="16" y="{mt + ph / 2:.1f}" text-anchor="middle" fill="#8b95a5" '
        f'font-family="ui-monospace,monospace" font-size="10.5" letter-spacing="0.06em" '
        f'transform="rotate(-90 16 {mt + ph / 2:.1f})">{_esc(y_title)}</text>'
    )

    # Compact top legend
    parts.append(
        f'<circle cx="{ml + 6}" cy="16" r="4" fill="#38bdf8"/>'
        f'<text x="{ml + 14}" y="19.5" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="9.5">native</text>'
        f'<polygon points="{ml + 68},11.5 {ml + 72.5},16 {ml + 68},20.5 {ml + 63.5},16" fill="#60a5fa"/>'
        f'<text x="{ml + 77}" y="19.5" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="9.5">mixed</text>'
        f'<polygon points="{ml + 126},11.5 {ml + 121.5},20 {ml + 130.5},20" fill="#0d1015" stroke="#f59e0b" stroke-width="1.6"/>'
        f'<text x="{ml + 135}" y="19.5" fill="#f59e0b" font-family="ui-monospace,monospace" font-size="9.5">emulated probe</text>'
        f'<circle cx="{ml + 236}" cy="16" r="4" fill="#34d399"/>'
        f'<text x="{ml + 244}" y="19.5" fill="#34d399" font-family="ui-monospace,monospace" font-size="9.5">winner</text>'
        f'<circle cx="{ml + 296}" cy="16" r="4" fill="#f87171"/>'
        f'<text x="{ml + 304}" y="19.5" fill="#f87171" font-family="ui-monospace,monospace" font-size="9.5">precision cliff</text>'
        f'<line x1="{ml + 402}" y1="16" x2="{ml + 422}" y2="16" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5,3"/>'
        f'<text x="{ml + 428}" y="19.5" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="9.5">native Pareto</text>'
    )

    parts.append("</svg>")
    return "".join(parts)


def _render_hbm_table_rows_html(slice_entries: list[dict[str, Any]]) -> str:
    if not slice_entries:
        return '<tr><td colspan="10" class="empty-cell">No measured runs match the selected filters.</td></tr>'

    max_hbm = max((float(e["peak_hbm_gib"]) for e in slice_entries), default=0.0)
    rows: list[str] = []
    for e in slice_entries:
        cap = float(e["gpu_hbm_gib"]) if _is_finite(e["gpu_hbm_gib"]) else max_hbm
        hbm_pct = min(100.0, (float(e["peak_hbm_gib"]) / cap) * 100.0) if cap > 0 else 0.0

        # Mode badge
        mode = e["precision_mode"]
        mode_cls = "mode-native" if mode == "native" else ("mode-mixed" if mode == "mixed" else "mode-emul")

        # Speedup display (NEVER show fake speedup for emulated runs)
        if e["is_emulated"]:
            sp_html = '<span class="muted">n/a (emul)</span>'
        elif _is_finite(e["speedup_vs_bf16"]):
            sp = float(e["speedup_vs_bf16"])
            sp_cls = "pos" if sp >= 1.05 else "neutral"
            sp_html = f'<span class="{sp_cls}">{sp:.2f}×</span>'
        else:
            sp_html = '<span class="muted">—</span>'

        # Roofline util
        if e["is_emulated"]:
            util_html = '<span class="warn-txt">emul</span>'
        elif _is_finite(e["roofline_util_pct"]):
            reg = f'<span class="sub-cell">{_esc(e["roofline_regime"])}</span>' if e["roofline_regime"] else ""
            util_html = f'{float(e["roofline_util_pct"]):.1f}%{reg}'
        else:
            util_html = '<span class="muted">—</span>'

        # HBM delta
        hbm_delta_html = ""
        if _is_finite(e["hbm_saved_gib"]) and float(e["peak_hbm_gib"]) > 0:
            saved = float(e["hbm_saved_gib"])
            if abs(saved) >= 0.005:
                sign = "-" if saved > 0 else "+"
                cls = "pos" if saved > 0 else "neg"
                hbm_delta_html = f'<span class="sub-cell {cls}">{sign}{abs(saved):.2f} GiB</span>'

        # Loss & Grad cells
        dl_mean = (
            f"{float(e['loss_mean_rel_delta_pct']):+.3f}%"
            if _is_finite(e["loss_mean_rel_delta_pct"])
            else "—"
        )
        dl_s1 = (
            f"s1 {float(e['step1_loss_rel_delta_pct']):+.3f}%"
            if _is_finite(e["step1_loss_rel_delta_pct"])
            else ""
        )
        gc_min = (
            f"{float(e['grad_cosine_sim_min']):.5f}"
            if _is_finite(e["grad_cosine_sim_min"])
            else "—"
        )
        gl2 = (
            f"L2 {float(e['grad_l2_rel_err']):.4f}"
            if _is_finite(e["grad_l2_rel_err"])
            else ""
        )

        # Fallback badge with native <details> inspection
        fb_events = e["fallback_events"]
        if not fb_events:
            fb_html = '<span class="fb-clean">0</span>'
        else:
            unexp = e["unexpected_fallback_count"]
            fb_cls = "fb-unexp" if unexp > 0 else "fb-exp"
            fb_label = f"{len(fb_events)} UNEXP" if unexp > 0 else f"{len(fb_events)} exp"
            items = "".join(
                f"<li><strong>{_esc(ev.get('kind', 'fallback'))}</strong> "
                f"<span class='muted'>(expected={_esc(ev.get('expected', 'true'))})</span>: "
                f"{_esc(ev.get('reason', ''))}</li>"
                for ev in fb_events
            )
            fb_html = (
                f'<details class="fb-details">'
                f'<summary class="fb-badge {fb_cls}">{_esc(fb_label)}</summary>'
                f'<ul class="fb-list">{items}</ul>'
                f"</details>"
            )

        # Budget status pill
        if not e["digest_parity_ok"]:
            status_html = '<span class="tag cliff">DIGEST ERR</span>'
        elif e.get("unanchored"):
            status_html = '<span class="tag emul" title="BF16 eager anchor OOMd; memory-unlock run without BF16 parity metrics">UNANCHORED</span>'
        elif e["effective_within_budget"]:
            status_html = '<span class="tag pass">PASS</span>'
        elif e["silent_grad_rotation"]:
            status_html = '<span class="tag cliff" title="Loss delta passed, but LoRA gradient cosine dropped below threshold">ROTATED</span>'
        else:
            status_html = '<span class="tag cliff">CLIFF</span>'

        win_mark = '<span class="win-pill">WINNER</span>' if e["is_recommended"] else ""
        row_cls = "row-winner" if e["is_recommended"] else ("row-emul" if e["is_emulated"] else "")

        rows.append(
            f'<tr class="{row_cls}">'
            f'<td><code>{_esc(e["regime"])}</code>{win_mark}<span class="sub-cell">{_esc(e["gpu_sku"])} · {_esc(e["shape"])}</span></td>'
            f'<td><span class="mode-pill {mode_cls}">{_esc(mode)}</span></td>'
            f'<td class="num">{_esc(_fmt_tok(float(e["tok_s_median"])))}<span class="sub-cell">[{_esc(_fmt_tok(float(e["tok_s_p10"])))}–{_esc(_fmt_tok(float(e["tok_s_p90"])))}]</span></td>'
            f'<td class="num">{sp_html}</td>'
            f'<td class="num">{util_html}</td>'
            f'<td class="num">{float(e["peak_hbm_gib"]):.2f}{hbm_delta_html}<div class="hbm-track"><span style="width:{hbm_pct:.1f}%"></span></div></td>'
            f'<td class="num">{_esc(dl_mean)}<span class="sub-cell">{_esc(dl_s1)}</span></td>'
            f'<td class="num">{_esc(gc_min)}<span class="sub-cell">{_esc(gl2)}</span></td>'
            f'<td>{fb_html}</td>'
            f'<td>{status_html}</td>'
            f"</tr>"
        )
    return "\n".join(rows)


def render_html(
    records: list[RunRecord],
    *,
    budget: dict[str, Any] | None = None,
    contract_path: Path | None = None,
) -> str:
    """Render self-contained, zero-CDN interactive dark Swiss-editorial HTML/SVG report."""
    active_budget = load_precision_budget(contract_path=contract_path, budget=budget)
    entries, recommendations, non_measured = _evaluate_records(records, active_budget)

    # Distinct filter options in deterministic order
    gpus = sorted({e["gpu_name"] for e in entries})
    models = sorted({e["model_id"] for e in entries})
    shapes = sorted(
        {e["shape"] for e in entries},
        key=lambda s: tuple(int(p) for p in s.split("x")) if "x" in s else (0, 0),
    )

    # Choose richest default slice (preferring H100 / most complete slice) for immediate landing visual
    default_gpu = gpus[0] if gpus else ""
    default_model = models[0] if models else ""
    default_shape = shapes[0] if shapes else ""
    if recommendations:
        def _slice_rank(rec: dict[str, Any]) -> tuple[int, int, int, str]:
            cnt = sum(
                1
                for e in entries
                if e["gpu_name"] == rec["gpu_name"]
                and e["model_id"] == rec["model_id"]
                and e["shape"] == rec["shape"]
            )
            prefer_h100 = 1 if rec["gpu_sku"] == "H100" else 0
            has_win = 1 if rec["recommended_regime"] else 0
            return (has_win, cnt, prefer_h100, rec["shape"])

        best_rec = max(recommendations, key=_slice_rank)
        default_gpu = best_rec["gpu_name"]
        default_model = best_rec["model_id"]
        default_shape = best_rec["shape"]

    initial_slice = [
        e
        for e in entries
        if e["gpu_name"] == default_gpu
        and e["model_id"] == default_model
        and e["shape"] == default_shape
    ]
    initial_rec = next(
        (
            r
            for r in recommendations
            if r["gpu_name"] == default_gpu
            and r["model_id"] == default_model
            and r["shape"] == default_shape
        ),
        None,
    )

    roofline_svg = _render_roofline_svg(initial_slice)
    pareto_svg = _render_pareto_svg(initial_slice, active_budget, x_mode="tok_s", y_mode="grad_cos")
    table_rows_html = _render_hbm_table_rows_html(initial_slice)

    is_synthetic = any(e["is_synthetic"] for e in entries)
    synth_badge = (
        '<span class="hdr-badge synth">SYNTHETIC FIXTURE</span>' if is_synthetic else ""
    )

    # Initial KPI values
    kpi_winner = initial_rec["recommended_regime"] if initial_rec and initial_rec["recommended_regime"] else "NONE"
    kpi_mode = (
        f"{initial_rec['recommended_precision_mode']} ({initial_rec['comp_precision_regime']})"
        if initial_rec and initial_rec["recommended_precision_mode"]
        else "—"
    )
    kpi_speedup = (
        f"{initial_rec['speedup_vs_bf16']:.2f}×"
        if initial_rec and _is_finite(initial_rec["speedup_vs_bf16"])
        else "—"
    )
    kpi_hbm = (
        f"-{initial_rec['hbm_saved_gib']:.2f} GiB"
        if initial_rec and _is_finite(initial_rec["hbm_saved_gib"]) and float(initial_rec["hbm_saved_gib"]) > 0
        else (
            f"{initial_rec['recommended_peak_hbm_gib']:.2f} GiB"
            if initial_rec and _is_finite(initial_rec["recommended_peak_hbm_gib"])
            else "—"
        )
    )
    kpi_roof = (
        f"{initial_rec['roofline_util_pct']:.1f}%"
        if initial_rec and _is_finite(initial_rec["roofline_util_pct"])
        else "—"
    )
    kpi_cos = (
        f"{initial_rec['grad_cosine_sim_min']:.5f}"
        if initial_rec and _is_finite(initial_rec["grad_cosine_sim_min"])
        else "—"
    )

    snippet_json = (
        json.dumps(initial_rec["comp_contract_snippet"], indent=2)
        if initial_rec and initial_rec["comp_contract_snippet"]
        else "// No passing native/mixed regime for selected slice."
    )

    # Filter <option> lists
    gpu_options = ['<option value="__ALL__">All GPU SKUs</option>'] + [
        f'<option value="{_esc(g)}"{" selected" if g == default_gpu else ""}>{_esc(g)}</option>'
        for g in gpus
    ]
    model_options = ['<option value="__ALL__">All Models</option>'] + [
        f'<option value="{_esc(m)}"{" selected" if m == default_model else ""}>{_esc(m)}</option>'
        for m in models
    ]
    shape_options = ['<option value="__ALL__">All Shapes</option>'] + [
        f'<option value="{_esc(s)}"{" selected" if s == default_shape else ""}>{_esc(s)}</option>'
        for s in shapes
    ]

    non_measured_block = ""
    if non_measured:
        nm_rows = "".join(
            f"<tr><td><code>{_esc(r['regime'])}</code></td><td>{_esc(r['gpu_name'])}</td>"
            f"<td><code>{_esc(r['shape'])}</code></td><td><span class='tag cliff'>{_esc(r['status'].upper())}</span></td>"
            f"<td class='muted'>{_esc(r.get('error_message') or '—')}</td></tr>"
            for r in non_measured
        )
        non_measured_block = f"""
  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="eyebrow">EXCLUDED RUNS</div>
        <h2>Non-Measured / Error Records ({len(non_measured)})</h2>
      </div>
    </div>
    <div class="table-wrap">
      <table>
        <thead><tr><th>Regime</th><th>GPU</th><th>Shape</th><th>Status</th><th>Error</th></tr></thead>
        <tbody>{nm_rows}</tbody>
      </table>
    </div>
  </section>"""

    payload = {
        "budget": active_budget,
        "entries": entries,
        "recommendations": recommendations,
        "defaults": {
            "gpu": default_gpu,
            "model": default_model,
            "shape": default_shape,
        },
    }
    payload_json = _safe_json_for_script(payload)

    meta_summary = (
        f"{len(gpus)} GPU SKU(s) · {len(models)} model(s) · {len(shapes)} shape(s) · {len(entries)} measured cell(s)"
        if entries
        else "No measured runs"
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>precision-cliff-bench — Roofline &amp; Precision-Budget Report</title>
<style>
  :root {{
    --bg: #0b0d10;
    --surface: #111419;
    --surface-2: #161a21;
    --line: #232833;
    --ink: #e6eaf0;
    --muted: #8b95a5;
    --subtle: #5d6778;
    --pass: #34d399;
    --native: #38bdf8;
    --mixed: #60a5fa;
    --emul: #f59e0b;
    --cliff: #f87171;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
    --sans: -apple-system, BlinkMacSystemFont, "Inter", "Helvetica Neue", Arial, sans-serif;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    font-size: 13.5px;
    line-height: 1.45;
    -webkit-font-smoothing: antialiased;
  }}
  .page {{
    max-width: 1120px;
    margin: 0 auto;
    padding: 28px 20px 64px;
  }}
  header.masthead {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: flex-end;
    gap: 16px;
    padding-bottom: 18px;
    border-bottom: 1px solid var(--line);
    margin-bottom: 18px;
  }}
  .eyebrow {{
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 4px;
  }}
  h1 {{
    font-size: 21px;
    font-weight: 600;
    letter-spacing: -0.02em;
    margin: 0;
    display: flex;
    align-items: center;
    gap: 10px;
  }}
  h2 {{
    font-size: 14.5px;
    font-weight: 600;
    letter-spacing: -0.01em;
    margin: 0;
  }}
  .meta-line {{
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    margin-top: 6px;
  }}
  .budget-strip {{
    font-family: var(--mono);
    font-size: 11px;
    color: var(--muted);
    background: var(--surface);
    border: 1px solid var(--line);
    padding: 8px 12px;
    display: flex;
    flex-wrap: wrap;
    gap: 14px;
  }}
  .budget-strip strong {{ color: var(--ink); font-weight: 600; }}
  .hdr-badge {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.06em;
    padding: 2px 7px;
    border-radius: 2px;
  }}
  .hdr-badge.synth {{
    background: #272011;
    color: var(--emul);
    border: 1px solid rgba(245, 158, 11, 0.45);
  }}
  .controls {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    padding: 12px 14px;
    background: var(--surface);
    border: 1px solid var(--line);
    margin-bottom: 16px;
  }}
  .ctrl-group {{
    display: flex;
    flex-direction: column;
    gap: 4px;
  }}
  .ctrl-group label {{
    font-family: var(--mono);
    font-size: 9.5px;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: var(--muted);
  }}
  select {{
    background: var(--bg);
    color: var(--ink);
    border: 1px solid var(--line);
    font-family: var(--mono);
    font-size: 12px;
    padding: 6px 10px;
    min-width: 170px;
    border-radius: 2px;
  }}
  select:focus {{ outline: 1px solid var(--native); border-color: var(--native); }}
  .ctrl-check {{
    display: flex;
    align-items: center;
    gap: 7px;
    margin-left: auto;
    font-family: var(--mono);
    font-size: 11.5px;
    color: var(--muted);
    cursor: pointer;
    user-select: none;
  }}
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 1px;
    background: var(--line);
    border: 1px solid var(--line);
    margin-bottom: 18px;
  }}
  @media (max-width: 820px) {{
    .kpi-grid {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }}
  }}
  .kpi {{
    background: var(--surface);
    padding: 12px 14px;
  }}
  .kpi-val {{
    font-family: var(--mono);
    font-size: 18px;
    font-weight: 600;
    font-variant-numeric: tabular-nums;
    margin-top: 4px;
    color: var(--ink);
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
  }}
  .kpi-val.accent {{ color: var(--pass); }}
  .kpi-sub {{
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--muted);
    margin-top: 2px;
  }}
  section.panel {{
    background: var(--surface);
    border: 1px solid var(--line);
    margin-bottom: 18px;
  }}
  .panel-head {{
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    padding: 12px 16px;
    border-bottom: 1px solid var(--line);
  }}
  .panel-body {{ padding: 12px 14px; }}
  .seg-wrap {{
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    align-items: center;
  }}
  .seg {{
    display: inline-flex;
    border: 1px solid var(--line);
    background: var(--bg);
  }}
  .seg button {{
    background: transparent;
    border: 0;
    color: var(--muted);
    font-family: var(--mono);
    font-size: 11px;
    padding: 5px 10px;
    cursor: pointer;
  }}
  .seg button.active {{
    background: var(--surface-2);
    color: var(--ink);
    font-weight: 600;
  }}
  .pcb-svg {{ display: block; width: 100%; height: auto; }}
  .pcb-hover-target {{ cursor: crosshair; }}
  .pcb-hover-target:hover {{ opacity: 0.92; }}
  .table-wrap {{ overflow-x: auto; }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 12px;
    font-variant-numeric: tabular-nums;
  }}
  th, td {{
    padding: 9px 11px;
    border-bottom: 1px solid var(--line);
    text-align: left;
    vertical-align: top;
  }}
  th {{
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: var(--muted);
    background: var(--surface-2);
    white-space: nowrap;
  }}
  td.num, th.num {{
    text-align: right;
    font-family: var(--mono);
    white-space: nowrap;
  }}
  code {{ font-family: var(--mono); font-size: 11.5px; }}
  .sub-cell {{
    display: block;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--muted);
    margin-top: 2px;
  }}
  .row-winner {{ background: rgba(52, 211, 153, 0.05); }}
  .row-emul {{ background: rgba(245, 158, 11, 0.03); }}
  .win-pill {{
    display: inline-block;
    margin-left: 6px;
    font-family: var(--mono);
    font-size: 9px;
    font-weight: 600;
    padding: 1px 5px;
    background: rgba(52, 211, 153, 0.14);
    color: var(--pass);
    border: 1px solid rgba(52, 211, 153, 0.35);
    vertical-align: middle;
  }}
  .mode-pill {{
    font-family: var(--mono);
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 2px;
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .mode-native {{ background: rgba(56, 189, 248, 0.12); color: var(--native); }}
  .mode-mixed {{ background: rgba(96, 165, 250, 0.14); color: var(--mixed); }}
  .mode-emul {{ background: rgba(245, 158, 11, 0.14); color: var(--emul); border: 1px dashed rgba(245, 158, 11, 0.5); }}
  .tag {{
    font-family: var(--mono);
    font-size: 10px;
    font-weight: 600;
    padding: 2px 7px;
    border-radius: 2px;
    display: inline-block;
    letter-spacing: 0.04em;
  }}
  .tag.pass {{ background: rgba(52, 211, 153, 0.14); color: var(--pass); }}
  .tag.cliff {{ background: rgba(248, 113, 113, 0.15); color: var(--cliff); }}
  .pos {{ color: var(--pass); }}
  .neg {{ color: var(--cliff); }}
  .neutral {{ color: var(--ink); }}
  .muted {{ color: var(--muted); }}
  .warn-txt {{ color: var(--emul); }}
  .hbm-track {{
    height: 3px;
    background: #1d222c;
    margin-top: 5px;
    overflow: hidden;
    min-width: 72px;
  }}
  .hbm-track span {{
    display: block;
    height: 100%;
    background: #64748b;
  }}
  .fb-clean {{ font-family: var(--mono); color: var(--subtle); }}
  .fb-details {{ font-family: var(--mono); font-size: 10.5px; }}
  .fb-badge {{
    list-style: none;
    cursor: pointer;
    display: inline-block;
    padding: 2px 6px;
    border-radius: 2px;
    font-weight: 600;
    user-select: none;
  }}
  .fb-badge::-webkit-details-marker {{ display: none; }}
  .fb-exp {{ background: rgba(245, 158, 11, 0.14); color: var(--emul); border: 1px solid rgba(245, 158, 11, 0.35); }}
  .fb-unexp {{ background: rgba(248, 113, 113, 0.18); color: var(--cliff); border: 1px solid rgba(248, 113, 113, 0.45); }}
  .fb-list {{
    margin: 6px 0 0 0;
    padding: 8px 10px 8px 20px;
    background: var(--bg);
    border: 1px solid var(--line);
    color: var(--ink);
    font-size: 10.5px;
    min-width: 240px;
    white-space: normal;
  }}
  .fb-list li {{ margin-bottom: 4px; }}
  .snippet-wrap {{
    position: relative;
    background: var(--bg);
    border: 1px solid var(--line);
    padding: 12px 14px;
    overflow-x: auto;
  }}
  pre.snippet {{
    margin: 0;
    font-family: var(--mono);
    font-size: 11.5px;
    line-height: 1.5;
    color: #cbd5e1;
  }}
  .copy-btn {{
    background: var(--surface-2);
    color: var(--ink);
    border: 1px solid var(--line);
    font-family: var(--mono);
    font-size: 11px;
    padding: 5px 10px;
    cursor: pointer;
  }}
  .copy-btn:hover {{ border-color: var(--native); }}
  .empty-cell {{ text-align: center; color: var(--muted); padding: 24px; font-family: var(--mono); }}
  .tooltip {{
    position: fixed;
    pointer-events: none;
    z-index: 999;
    background: #0d1015;
    border: 1px solid #334155;
    padding: 10px 12px;
    font-family: var(--mono);
    font-size: 11px;
    color: var(--ink);
    max-width: 340px;
    display: none;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
  }}
  .tooltip .tt-title {{ font-weight: 600; margin-bottom: 6px; color: #fff; }}
  .tooltip .tt-grid {{ display: grid; grid-template-columns: auto 1fr; gap: 3px 12px; }}
  .tooltip .tt-k {{ color: var(--muted); }}
  .tooltip .tt-v {{ text-align: right; }}
  footer.foot {{
    margin-top: 24px;
    padding-top: 12px;
    border-top: 1px solid var(--line);
    font-family: var(--mono);
    font-size: 10.5px;
    color: var(--subtle);
    display: flex;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 8px;
  }}
</style>
</head>
<body>
<div class="page">
  <header class="masthead">
    <div>
      <div class="eyebrow">EMPIRICAL PRECISION-BUDGET &amp; ROOFLINE BENCHMARK</div>
      <h1>precision-cliff-bench {synth_badge}</h1>
      <div class="meta-line" id="pcb-meta">{_esc(meta_summary)}</div>
    </div>
    <div class="budget-strip">
      <span><strong>|ΔLoss|</strong> &le; {float(active_budget["loss_mean_max_rel_delta_pct"]):.2f}%</span>
      <span><strong>Grad Cos Min</strong> &ge; {float(active_budget["grad_cosine_sim_min"]):.3f}</span>
      <span><strong>Grad L2</strong> &le; {float(active_budget["grad_l2_rel_err_max"]):.2f}</span>
      <span><strong>Batch Digest</strong> {"EXACT" if active_budget.get("require_identical_batch_digest", True) else "RELAXED"}</span>
    </div>
  </header>

  <div class="controls" aria-label="Sweep Slice Filters">
    <div class="ctrl-group">
      <label for="f-gpu">GPU SKU</label>
      <select id="f-gpu">{"".join(gpu_options)}</select>
    </div>
    <div class="ctrl-group">
      <label for="f-model">Model</label>
      <select id="f-model">{"".join(model_options)}</select>
    </div>
    <div class="ctrl-group">
      <label for="f-shape">Shape (seq × batch)</label>
      <select id="f-shape">{"".join(shape_options)}</select>
    </div>
    <label class="ctrl-check">
      <input type="checkbox" id="f-emul" checked />
      Show Emulated Numerics Probes
    </label>
  </div>

  <div class="kpi-grid" id="pcb-kpis">
    <div class="kpi">
      <div class="eyebrow">RECOMMENDED WINNER</div>
      <div class="kpi-val accent" id="kpi-winner">{_esc(kpi_winner)}</div>
      <div class="kpi-sub" id="kpi-mode">mode: {_esc(kpi_mode)}</div>
    </div>
    <div class="kpi">
      <div class="eyebrow">VS BF16_EAGER</div>
      <div class="kpi-val" id="kpi-speedup">{_esc(kpi_speedup)}</div>
      <div class="kpi-sub">native / mixed only</div>
    </div>
    <div class="kpi">
      <div class="eyebrow">HBM HEADROOM</div>
      <div class="kpi-val" id="kpi-hbm">{_esc(kpi_hbm)}</div>
      <div class="kpi-sub">vs bf16_eager peak</div>
    </div>
    <div class="kpi">
      <div class="eyebrow">ROOFLINE UTIL</div>
      <div class="kpi-val" id="kpi-roof">{_esc(kpi_roof)}</div>
      <div class="kpi-sub">measured / ceiling</div>
    </div>
    <div class="kpi">
      <div class="eyebrow">GRAD COSINE MIN</div>
      <div class="kpi-val" id="kpi-cos">{_esc(kpi_cos)}</div>
      <div class="kpi-sub">gate &ge; {float(active_budget["grad_cosine_sim_min"]):.3f}</div>
    </div>
  </div>

  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="eyebrow">CHART 01 · HARDWARE CEILING</div>
        <h2>Actual Throughput vs. Theoretical Roofline</h2>
      </div>
      <div class="meta-line" style="margin:0;">Solid bars = hardware (native/mixed) · Hatched amber = emulated numerics probe</div>
    </div>
    <div class="panel-body" id="pcb-roofline">{roofline_svg}</div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="eyebrow">CHART 02 · FIDELITY VS THROUGHPUT</div>
        <h2>Precision-Cliff Pareto Frontier</h2>
      </div>
      <div class="seg-wrap">
        <div class="seg" role="group" aria-label="X Axis Metric">
          <button type="button" class="active" data-xmode="tok_s">tok/s</button>
          <button type="button" data-xmode="speedup">Speedup ×</button>
        </div>
        <div class="seg" role="group" aria-label="Y Axis Metric">
          <button type="button" class="active" data-ymode="grad_cos">Grad Cos Min</button>
          <button type="button" data-ymode="loss_delta">|ΔLoss %|</button>
        </div>
      </div>
    </div>
    <div class="panel-body" id="pcb-pareto">{pareto_svg}</div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="eyebrow">TABLE 03 · MEMORY, SPEEDUP &amp; FALLBACK AUDIT</div>
        <h2>Peak HBM Footprint &amp; Speedup Comparison</h2>
      </div>
      <div class="meta-line" style="margin:0;">Click any fallback badge to inspect structured fallback events</div>
    </div>
    <div class="table-wrap">
      <table>
        <thead>
          <tr>
            <th>Regime</th>
            <th>Mode</th>
            <th class="num">tok/s (p10–p90)</th>
            <th class="num">Speedup</th>
            <th class="num">Roofline %</th>
            <th class="num">Peak HBM (GiB)</th>
            <th class="num">ΔLoss %</th>
            <th class="num">Grad Cos Min</th>
            <th>Fallbacks</th>
            <th>Budget</th>
          </tr>
        </thead>
        <tbody id="pcb-tbody">
          {table_rows_html}
        </tbody>
      </table>
    </div>
  </section>

  <section class="panel">
    <div class="panel-head">
      <div>
        <div class="eyebrow">DAY-0 COMP-PROTOCOL EXPORT</div>
        <h2>Ready-to-Paste <code>.comp/contract.json</code> Snippet</h2>
      </div>
      <button type="button" class="copy-btn" id="pcb-copy">Copy JSON</button>
    </div>
    <div class="panel-body">
      <div class="snippet-wrap">
        <pre class="snippet" id="pcb-snippet">{_esc(snippet_json)}</pre>
      </div>
    </div>
  </section>
  {non_measured_block}

  <footer class="foot">
    <span>precision-cliff-bench · self-contained report (zero CDN dependencies)</span>
    <span>Emulated probes record numerical cliffs only and are excluded from native speedup winners.</span>
  </footer>
</div>

<div class="tooltip" id="pcb-tooltip" role="tooltip"></div>
<script id="pcb-data" type="application/json">{payload_json}</script>
<script>
(function() {{
  "use strict";
  const dataEl = document.getElementById("pcb-data");
  if (!dataEl) return;
  const DATA = JSON.parse(dataEl.textContent || "{{}}");
  const BUDGET = DATA.budget || {{}};
  const ENTRIES = DATA.entries || [];
  const RECS = DATA.recommendations || [];

  const state = {{
    gpu: (document.getElementById("f-gpu") || {{}}).value || "__ALL__",
    model: (document.getElementById("f-model") || {{}}).value || "__ALL__",
    shape: (document.getElementById("f-shape") || {{}}).value || "__ALL__",
    showEmul: true,
    xMode: "tok_s",
    yMode: "grad_cos"
  }};

  function esc(v) {{
    return String(v == null ? "" : v)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }}

  function isFiniteNum(v) {{
    return typeof v === "number" && Number.isFinite(v);
  }}

  function fmtTok(v) {{
    if (!isFiniteNum(v)) return "—";
    return v >= 10000
      ? Math.round(v).toLocaleString("en-US")
      : v.toLocaleString("en-US", {{ minimumFractionDigits: 1, maximumFractionDigits: 1 }});
  }}

  function getFiltered() {{
    return ENTRIES.filter(function(e) {{
      if (state.gpu !== "__ALL__" && e.gpu_name !== state.gpu) return false;
      if (state.model !== "__ALL__" && e.model_id !== state.model) return false;
      if (state.shape !== "__ALL__" && e.shape !== state.shape) return false;
      if (!state.showEmul && e.is_emulated) return false;
      return true;
    }});
  }}

  function getMatchingRecs() {{
    return RECS.filter(function(r) {{
      if (state.gpu !== "__ALL__" && r.gpu_name !== state.gpu) return false;
      if (state.model !== "__ALL__" && r.model_id !== state.model) return false;
      if (state.shape !== "__ALL__" && r.shape !== state.shape) return false;
      return true;
    }});
  }}

  function computePareto(list, xKey, yMode) {{
    const pts = [];
    for (let i = 0; i < list.length; i++) {{
      const e = list[i];
      if (e.is_emulated || e.precision_mode === "emulated") continue;
      const xv = e[xKey];
      const yv = yMode === "loss_delta"
        ? (isFiniteNum(e.loss_mean_rel_delta_pct) ? Math.abs(e.loss_mean_rel_delta_pct) : null)
        : e.grad_cosine_sim_min;
      if (isFiniteNum(xv) && isFiniteNum(yv)) pts.push({{ x: xv, y: yv, e: e }});
    }}
    const maxY = yMode === "grad_cos";
    const out = [];
    for (let i = 0; i < pts.length; i++) {{
      let dom = false;
      for (let j = 0; j < pts.length; j++) {{
        if (i === j) continue;
        if (maxY) {{
          if (pts[j].x >= pts[i].x && pts[j].y >= pts[i].y && (pts[j].x > pts[i].x || pts[j].y > pts[i].y)) {{
            dom = true; break;
          }}
        }} else {{
          if (pts[j].x >= pts[i].x && pts[j].y <= pts[i].y && (pts[j].x > pts[i].x || pts[j].y < pts[i].y)) {{
            dom = true; break;
          }}
        }}
      }}
      if (!dom) out.push(pts[i]);
    }}
    out.sort(function(a, b) {{ return a.x - b.x || (maxY ? b.y - a.y : a.y - b.y); }});
    return out;
  }}

  function renderRoofline(list) {{
    const w = 920, leftPad = 196, rightPad = 216, plotW = w - leftPad - rightPad;
    const topPad = 38, rowH = 34, sepH = 34;
    if (!list.length) {{
      return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + w + ' 120" width="100%" role="img" aria-label="Actual vs Theoretical Roofline Chart">'
        + '<rect x="0" y="0" width="' + w + '" height="120" fill="#111419"/>'
        + '<text x="' + (w / 2) + '" y="66" text-anchor="middle" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="12">No measured runs for current filter.</text></svg>';
    }}
    const hwRows = list.filter(function(e) {{ return !e.is_emulated; }});
    const emulRows = list.filter(function(e) {{ return e.is_emulated; }});
    let maxVal = 1.0;
    list.forEach(function(e) {{
      maxVal = Math.max(maxVal, e.tok_s_median || 0, e.tok_s_p90 || 0, isFiniteNum(e.roofline_tok_s) ? e.roofline_tok_s : 0);
    }});
    const xMax = maxVal * 1.08;
    const bodyH = hwRows.length * rowH + (emulRows.length ? sepH + emulRows.length * rowH : 0);
    const h = Math.max(140, topPad + bodyH + 36);
    function sx(v) {{ return leftPad + (Math.max(0, v) / xMax) * plotW; }}
    const multiSlice = (state.gpu === "__ALL__" || state.shape === "__ALL__");

    const p = [];
    p.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + w + ' ' + h + '" width="100%" class="pcb-svg" role="img" aria-label="Actual vs Theoretical Roofline Throughput">');
    p.push('<defs><pattern id="pcb-emul-hatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
      + '<rect width="8" height="8" fill="#181510"/><line x1="0" y1="0" x2="0" y2="8" stroke="#f59e0b" stroke-width="2" stroke-opacity="0.55"/></pattern></defs>');
    p.push('<rect x="0" y="0" width="' + w + '" height="' + h + '" fill="#111419"/>');
    p.push('<text x="12" y="20" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10" letter-spacing="0.06em">REGIME / MODE</text>');
    p.push('<text x="' + leftPad + '" y="20" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10" letter-spacing="0.06em">MEASURED TOK/S VS ROOFLINE CEILING</text>');
    p.push('<text x="' + (w - 134) + '" y="20" text-anchor="end" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">MEASURED</text>');
    p.push('<text x="' + (w - 64) + '" y="20" text-anchor="end" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">CEILING</text>');
    p.push('<text x="' + (w - 10) + '" y="20" text-anchor="end" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">UTIL</text>');
    p.push('<line x1="0" y1="28" x2="' + w + '" y2="28" stroke="#232833" stroke-width="1"/>');

    for (let i = 0; i <= 4; i++) {{
      const frac = i / 4.0;
      const gx = leftPad + frac * plotW;
      p.push('<line x1="' + gx.toFixed(1) + '" y1="29" x2="' + gx.toFixed(1) + '" y2="' + (h - 24) + '" stroke="#1c212b" stroke-width="1"/>');
      p.push('<text x="' + gx.toFixed(1) + '" y="' + (h - 8) + '" text-anchor="middle" fill="#6f7a8c" font-family="ui-monospace,monospace" font-size="10">' + esc(fmtTok(xMax * frac)) + '</text>');
    }}

    function addRow(e, yTop, isEmulSec) {{
      const cy = yTop + rowH / 2;
      const barY = yTop + 8, barH = 16;
      const dotCol = isEmulSec
        ? (e.effective_within_budget ? "#f59e0b" : "#f87171")
        : (e.effective_within_budget ? "#34d399" : "#f87171");
      const lblCol = isEmulSec ? "#c4a875" : "#e6eaf0";
      let subTxt = e.precision_mode.toUpperCase();
      if (multiSlice) subTxt = e.gpu_sku + " " + e.shape + " · " + subTxt;
      else if (e.is_recommended) subTxt += " · WINNER";
      else if (e.silent_grad_rotation) subTxt += " · GRAD ROT";
      else if (!e.effective_within_budget) subTxt += " · CLIFF";
      const subCol = e.is_recommended ? "#34d399" : (isEmulSec ? "#f59e0b" : (!e.effective_within_budget ? "#f87171" : "#7b879a"));

      p.push('<g class="pcb-hover-target" data-regime="' + esc(e.regime) + '" data-gpu="' + esc(e.gpu_name) + '" data-shape="' + esc(e.shape) + '" data-model="' + esc(e.model_id) + '">');
      p.push('<rect x="0" y="' + yTop.toFixed(1) + '" width="' + w + '" height="' + rowH + '" fill="transparent"/>');
      p.push('<circle cx="14" cy="' + cy.toFixed(1) + '" r="3.2" fill="' + dotCol + '"/>');
      p.push('<text x="24" y="' + (cy - 1).toFixed(1) + '" fill="' + lblCol + '" font-family="ui-monospace,monospace" font-size="11.5" font-weight="' + (e.is_recommended ? "600" : "400") + '">' + esc(e.regime) + '</text>');
      p.push('<text x="24" y="' + (cy + 11).toFixed(1) + '" fill="' + subCol + '" font-family="ui-monospace,monospace" font-size="9" letter-spacing="0.04em">' + esc(subTxt) + '</text>');

      if (isFiniteNum(e.roofline_tok_s) && e.roofline_tok_s > 0) {{
        const rx = sx(e.roofline_tok_s);
        p.push('<rect x="' + leftPad + '" y="' + (barY - 2).toFixed(1) + '" width="' + Math.max(1, rx - leftPad).toFixed(1) + '" height="' + (barH + 4) + '" rx="2" fill="#19202b" stroke="#283244" stroke-width="1"/>');
        p.push('<line x1="' + rx.toFixed(1) + '" y1="' + (barY - 4).toFixed(1) + '" x2="' + rx.toFixed(1) + '" y2="' + (barY + barH + 4).toFixed(1) + '" stroke="#64748b" stroke-width="1.8"/>');
      }}

      const bw = Math.max(2, sx(e.tok_s_median) - leftPad);
      if (isEmulSec) {{
        p.push('<rect x="' + leftPad + '" y="' + barY.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + barH + '" rx="2" fill="url(#pcb-emul-hatch)" stroke="#f59e0b" stroke-width="1.3" stroke-dasharray="3,2"/>');
      }} else {{
        const barCol = !e.effective_within_budget ? "#f87171" : (e.is_recommended ? "#34d399" : (e.precision_mode === "mixed" ? "#60a5fa" : "#38bdf8"));
        p.push('<rect x="' + leftPad + '" y="' + barY.toFixed(1) + '" width="' + bw.toFixed(1) + '" height="' + barH + '" rx="2" fill="' + barCol + '"/>');
        if (isFiniteNum(e.tok_s_p10) && isFiniteNum(e.tok_s_p90) && e.tok_s_p90 > e.tok_s_p10) {{
          const x10 = sx(e.tok_s_p10), x90 = sx(e.tok_s_p90);
          p.push('<line x1="' + x10.toFixed(1) + '" y1="' + cy.toFixed(1) + '" x2="' + x90.toFixed(1) + '" y2="' + cy.toFixed(1) + '" stroke="#e6eaf0" stroke-width="1.2" stroke-opacity="0.85"/>');
          p.push('<line x1="' + x10.toFixed(1) + '" y1="' + (cy - 3).toFixed(1) + '" x2="' + x10.toFixed(1) + '" y2="' + (cy + 3).toFixed(1) + '" stroke="#e6eaf0" stroke-width="1.2"/>');
          p.push('<line x1="' + x90.toFixed(1) + '" y1="' + (cy - 3).toFixed(1) + '" x2="' + x90.toFixed(1) + '" y2="' + (cy + 3).toFixed(1) + '" stroke="#e6eaf0" stroke-width="1.2"/>');
        }}
      }}

      const roofStr = isFiniteNum(e.roofline_tok_s) ? fmtTok(e.roofline_tok_s) : "—";
      const utilStr = isEmulSec ? "EMUL" : (isFiniteNum(e.roofline_util_pct) ? e.roofline_util_pct.toFixed(1) + "%" : "—");
      const utilCol = isEmulSec ? "#f59e0b" : (e.is_recommended ? "#34d399" : (isFiniteNum(e.roofline_util_pct) ? "#cbd5e1" : "#6f7a8c"));
      p.push('<text x="' + (w - 134) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="end" fill="' + lblCol + '" font-family="ui-monospace,monospace" font-size="11.5">' + esc(fmtTok(e.tok_s_median)) + '</text>');
      p.push('<text x="' + (w - 64) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="end" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="11">' + esc(roofStr) + '</text>');
      p.push('<text x="' + (w - 10) + '" y="' + (cy + 4).toFixed(1) + '" text-anchor="end" fill="' + utilCol + '" font-family="ui-monospace,monospace" font-size="11" font-weight="600">' + esc(utilStr) + '</text>');
      p.push('</g>');
    }}

    let yCur = topPad;
    hwRows.forEach(function(e) {{ addRow(e, yCur, false); yCur += rowH; }});
    if (emulRows.length) {{
      const sepY = yCur + 6;
      p.push('<rect x="0" y="' + sepY.toFixed(1) + '" width="' + w + '" height="22" fill="#1a1610"/>');
      p.push('<line x1="0" y1="' + sepY.toFixed(1) + '" x2="' + w + '" y2="' + sepY.toFixed(1) + '" stroke="#f59e0b" stroke-width="1" stroke-dasharray="4,3" stroke-opacity="0.65"/>');
      p.push('<text x="12" y="' + (sepY + 14.5).toFixed(1) + '" fill="#f59e0b" font-family="ui-monospace,monospace" font-size="9.5" font-weight="600" letter-spacing="0.06em">EMULATED NUMERICS PROBES — SOFTWARE EMULATION ONLY (NOT NATIVE THROUGHPUT / EXCLUDED FROM WINNERS)</text>');
      yCur += sepH;
      emulRows.forEach(function(e) {{ addRow(e, yCur, true); yCur += rowH; }});
    }}
    p.push('</svg>');
    return p.join("");
  }}

  function renderPareto(list) {{
    const w = 920, h = 370, ml = 74, mr = 34, mt = 34, mb = 52;
    const pw = w - ml - mr, ph = h - mt - mb;
    const xKey = state.xMode === "speedup" ? "speedup_vs_bf16" : "tok_s_median";
    const cosThresh = Number(BUDGET.grad_cosine_sim_min || 0.99);
    const lossThresh = Number(BUDGET.loss_mean_max_rel_delta_pct || 0.5);

    const pts = [];
    list.forEach(function(e) {{
      const xv = e[xKey];
      const yv = state.yMode === "loss_delta"
        ? (isFiniteNum(e.loss_mean_rel_delta_pct) ? Math.abs(e.loss_mean_rel_delta_pct) : null)
        : e.grad_cosine_sim_min;
      if (isFiniteNum(xv) && isFiniteNum(yv)) pts.push({{ x: xv, y: yv, e: e }});
    }});
    if (!pts.length) {{
      return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + w + ' 160" width="100%" role="img" aria-label="Precision-Cliff Pareto Frontier">'
        + '<rect x="0" y="0" width="' + w + '" height="160" fill="#111419"/>'
        + '<text x="' + (w / 2) + '" y="84" text-anchor="middle" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="12">No comparable fidelity points for current filter.</text></svg>';
    }}

    const xs = pts.map(function(p) {{ return p.x; }});
    const ys = pts.map(function(p) {{ return p.y; }});
    let xMin = state.xMode === "speedup" ? Math.min(0.85, Math.min.apply(null, xs) * 0.92) : 0;
    let xMax = state.xMode === "speedup" ? Math.max(1.25, Math.max.apply(null, xs) * 1.12) : Math.max.apply(null, xs) * 1.14;
    if (xMax <= xMin) xMax = xMin + 1;

    let yMin, yMax;
    if (state.yMode === "grad_cos") {{
      const yLow = Math.min(Math.min.apply(null, ys), cosThresh);
      const span = Math.max(0.015, 1.0 - yLow);
      yMin = Math.max(0, yLow - span * 0.22);
      yMax = 1.0025;
    }} else {{
      yMin = 0;
      yMax = Math.max(Math.max.apply(null, ys) * 1.22, lossThresh * 1.65, 0.75);
    }}

    function sx(v) {{ return ml + ((v - xMin) / (xMax - xMin)) * pw; }}
    function sy(v) {{ return mt + (1 - (v - yMin) / (yMax - yMin)) * ph; }}

    const p = [];
    p.push('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 ' + w + ' ' + h + '" width="100%" class="pcb-svg" role="img" aria-label="Precision-Cliff Pareto Frontier">');
    p.push('<rect x="0" y="0" width="' + w + '" height="' + h + '" fill="#111419"/>');
    p.push('<rect x="' + ml + '" y="' + mt + '" width="' + pw + '" height="' + ph + '" fill="#0d1015" stroke="#232833" stroke-width="1"/>');

    if (state.yMode === "grad_cos") {{
      const by = sy(cosThresh);
      p.push('<rect x="' + (ml + 1) + '" y="' + (mt + 1) + '" width="' + (pw - 2) + '" height="' + Math.max(0, by - mt - 1).toFixed(1) + '" fill="#34d399" fill-opacity="0.08"/>');
      p.push('<line x1="' + ml + '" y1="' + by.toFixed(1) + '" x2="' + (ml + pw) + '" y2="' + by.toFixed(1) + '" stroke="#34d399" stroke-width="1.3" stroke-dasharray="5,4"/>');
      p.push('<text x="' + (ml + pw - 8) + '" y="' + Math.max(mt + 14, by - 6).toFixed(1) + '" text-anchor="end" fill="#34d399" font-family="ui-monospace,monospace" font-size="10" font-weight="600">PRECISION BUDGET ZONE (grad_cos_min &gt;= ' + cosThresh.toFixed(3) + ' &amp; |ΔLoss| &lt;= ' + lossThresh.toFixed(2) + '%)</text>');
    }} else {{
      const by = sy(lossThresh);
      p.push('<rect x="' + (ml + 1) + '" y="' + by.toFixed(1) + '" width="' + (pw - 2) + '" height="' + Math.max(0, mt + ph - by - 1).toFixed(1) + '" fill="#34d399" fill-opacity="0.08"/>');
      p.push('<line x1="' + ml + '" y1="' + by.toFixed(1) + '" x2="' + (ml + pw) + '" y2="' + by.toFixed(1) + '" stroke="#34d399" stroke-width="1.3" stroke-dasharray="5,4"/>');
      p.push('<text x="' + (ml + pw - 8) + '" y="' + Math.max(mt + 14, by - 6).toFixed(1) + '" text-anchor="end" fill="#34d399" font-family="ui-monospace,monospace" font-size="10" font-weight="600">PRECISION BUDGET ZONE (|ΔLoss| &lt;= ' + lossThresh.toFixed(2) + '% &amp; grad_cos_min &gt;= ' + cosThresh.toFixed(3) + ')</text>');
    }}

    for (let i = 0; i <= 5; i++) {{
      const xv = xMin + (i / 5) * (xMax - xMin);
      const gx = sx(xv);
      p.push('<line x1="' + gx.toFixed(1) + '" y1="' + mt + '" x2="' + gx.toFixed(1) + '" y2="' + (mt + ph) + '" stroke="#1b2029" stroke-width="1"/>');
      const xl = state.xMode === "speedup" ? xv.toFixed(2) + "x" : fmtTok(xv);
      p.push('<text x="' + gx.toFixed(1) + '" y="' + (mt + ph + 18) + '" text-anchor="middle" fill="#7b879a" font-family="ui-monospace,monospace" font-size="10">' + esc(xl) + '</text>');
    }}
    for (let i = 0; i <= 4; i++) {{
      const yv = yMin + (i / 4) * (yMax - yMin);
      const gy = sy(yv);
      p.push('<line x1="' + ml + '" y1="' + gy.toFixed(1) + '" x2="' + (ml + pw) + '" y2="' + gy.toFixed(1) + '" stroke="#1b2029" stroke-width="1"/>');
      const yl = state.yMode === "grad_cos" ? yv.toFixed(4) : yv.toFixed(2) + "%";
      p.push('<text x="' + (ml - 8) + '" y="' + (gy + 3.5).toFixed(1) + '" text-anchor="end" fill="#7b879a" font-family="ui-monospace,monospace" font-size="10">' + esc(yl) + '</text>');
    }}

    if (state.xMode === "speedup" && xMin <= 1.0 && 1.0 <= xMax) {{
      const rx = sx(1.0);
      p.push('<line x1="' + rx.toFixed(1) + '" y1="' + mt + '" x2="' + rx.toFixed(1) + '" y2="' + (mt + ph) + '" stroke="#475569" stroke-width="1" stroke-dasharray="3,3"/>');
    }}

    const frontier = computePareto(list, xKey, state.yMode);
    if (frontier.length >= 2) {{
      const ptsStr = frontier.map(function(pt) {{ return sx(pt.x).toFixed(1) + "," + sy(pt.y).toFixed(1); }}).join(" ");
      p.push('<polyline fill="none" stroke="#38bdf8" stroke-width="1.8" stroke-opacity="0.75" stroke-dasharray="6,3" points="' + ptsStr + '"/>');
    }}

    const multiSlice = (state.gpu === "__ALL__" || state.shape === "__ALL__");
    const placed = [];
    pts.sort(function(a, b) {{ return b.x - a.x || a.y - b.y; }});
    pts.forEach(function(pt) {{
      const e = pt.e;
      const px = sx(pt.x), py = sy(pt.y);
      p.push('<g class="pcb-hover-target" data-regime="' + esc(e.regime) + '" data-gpu="' + esc(e.gpu_name) + '" data-shape="' + esc(e.shape) + '" data-model="' + esc(e.model_id) + '">');
      if (e.is_emulated) {{
        const tri = px.toFixed(1) + "," + (py - 6.5).toFixed(1) + " " + (px - 6.2).toFixed(1) + "," + (py + 5).toFixed(1) + " " + (px + 6.2).toFixed(1) + "," + (py + 5).toFixed(1);
        p.push('<polygon points="' + tri + '" fill="#0d1015" stroke="' + (e.effective_within_budget ? "#f59e0b" : "#f87171") + '" stroke-width="2"/>');
      }} else if (e.precision_mode === "mixed") {{
        const col = e.is_recommended ? "#34d399" : (e.effective_within_budget ? "#60a5fa" : "#f87171");
        if (e.is_recommended) p.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="10.5" fill="none" stroke="#34d399" stroke-width="1.4" stroke-opacity="0.65"/>');
        const dia = px.toFixed(1) + "," + (py - 6.5).toFixed(1) + " " + (px + 6.5).toFixed(1) + "," + py.toFixed(1) + " " + px.toFixed(1) + "," + (py + 6.5).toFixed(1) + " " + (px - 6.5).toFixed(1) + "," + py.toFixed(1);
        p.push('<polygon points="' + dia + '" fill="' + col + '" stroke="#0b0d10" stroke-width="1.2"/>');
      }} else {{
        const col = e.is_recommended ? "#34d399" : (e.effective_within_budget ? "#38bdf8" : "#f87171");
        if (e.is_recommended) p.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="10.5" fill="none" stroke="#34d399" stroke-width="1.4" stroke-opacity="0.65"/>');
        p.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="5.5" fill="' + col + '" stroke="#0b0d10" stroke-width="1.2"/>');
      }}
      if (e.silent_grad_rotation) {{
        p.push('<circle cx="' + px.toFixed(1) + '" cy="' + py.toFixed(1) + '" r="9.5" fill="none" stroke="#f87171" stroke-width="1.2" stroke-dasharray="2,2"/>');
      }}
      const anchor = px > (ml + pw - 135) ? "end" : "start";
      const lx = anchor === "end" ? px - 11 : px + 11;
      let ly = py + 3.5;
      for (let k = 0; k < placed.length; k++) {{
        if (Math.abs(lx - placed[k][0]) < 110 && Math.abs(ly - placed[k][1]) < 13) {{
          ly = (ly + 14 < mt + ph - 6) ? placed[k][1] + 14 : placed[k][1] - 14;
        }}
      }}
      placed.push([lx, ly]);
      let tag = multiSlice ? (e.gpu_sku + "·" + e.regime) : e.regime;
      if (e.is_emulated) tag += " [emul]";
      else if (e.silent_grad_rotation) tag += " [rot]";
      const lCol = e.is_emulated ? "#f59e0b" : (!e.effective_within_budget ? "#f87171" : (e.is_recommended ? "#34d399" : "#cbd5e1"));
      p.push('<text x="' + lx.toFixed(1) + '" y="' + ly.toFixed(1) + '" text-anchor="' + anchor + '" fill="' + lCol + '" font-family="ui-monospace,monospace" font-size="10">' + esc(tag) + '</text>');
      p.push('</g>');
    }});

    const xTitle = state.xMode === "speedup" ? "SPEEDUP VS BF16_EAGER (×)" : "THROUGHPUT (TOK/S MEDIAN)";
    const yTitle = state.yMode === "grad_cos" ? "GRAD COSINE SIM MIN" : "|MEAN ΔLOSS %|";
    p.push('<text x="' + (ml + pw / 2).toFixed(1) + '" y="' + (h - 10) + '" text-anchor="middle" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="10.5" letter-spacing="0.06em">' + esc(xTitle) + '</text>');
    p.push('<text x="16" y="' + (mt + ph / 2).toFixed(1) + '" text-anchor="middle" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="10.5" letter-spacing="0.06em" transform="rotate(-90 16 ' + (mt + ph / 2).toFixed(1) + ')">' + esc(yTitle) + '</text>');
    p.push('<circle cx="' + (ml + 6) + '" cy="16" r="4" fill="#38bdf8"/><text x="' + (ml + 14) + '" y="19.5" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="9.5">native</text>');
    p.push('<polygon points="' + (ml + 68) + ',11.5 ' + (ml + 72.5) + ',16 ' + (ml + 68) + ',20.5 ' + (ml + 63.5) + ',16" fill="#60a5fa"/><text x="' + (ml + 77) + '" y="19.5" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="9.5">mixed</text>');
    p.push('<polygon points="' + (ml + 126) + ',11.5 ' + (ml + 121.5) + ',20 ' + (ml + 130.5) + ',20" fill="#0d1015" stroke="#f59e0b" stroke-width="1.6"/><text x="' + (ml + 135) + '" y="19.5" fill="#f59e0b" font-family="ui-monospace,monospace" font-size="9.5">emulated probe</text>');
    p.push('<circle cx="' + (ml + 236) + '" cy="16" r="4" fill="#34d399"/><text x="' + (ml + 244) + '" y="19.5" fill="#34d399" font-family="ui-monospace,monospace" font-size="9.5">winner</text>');
    p.push('<circle cx="' + (ml + 296) + '" cy="16" r="4" fill="#f87171"/><text x="' + (ml + 304) + '" y="19.5" fill="#f87171" font-family="ui-monospace,monospace" font-size="9.5">precision cliff</text>');
    p.push('<line x1="' + (ml + 402) + '" y1="16" x2="' + (ml + 422) + '" y2="16" stroke="#38bdf8" stroke-width="1.8" stroke-dasharray="5,3"/><text x="' + (ml + 428) + '" y="19.5" fill="#8b95a5" font-family="ui-monospace,monospace" font-size="9.5">native Pareto</text>');
    p.push('</svg>');
    return p.join("");
  }}

  function renderTable(list) {{
    if (!list.length) return '<tr><td colspan="10" class="empty-cell">No measured runs match the selected filters.</td></tr>';
    let maxHbm = 0;
    list.forEach(function(e) {{ if (e.peak_hbm_gib > maxHbm) maxHbm = e.peak_hbm_gib; }});
    return list.map(function(e) {{
      const cap = isFiniteNum(e.gpu_hbm_gib) ? e.gpu_hbm_gib : maxHbm;
      const hbmPct = cap > 0 ? Math.min(100, (e.peak_hbm_gib / cap) * 100) : 0;
      const modeCls = e.precision_mode === "native" ? "mode-native" : (e.precision_mode === "mixed" ? "mode-mixed" : "mode-emul");
      let spHtml = '<span class="muted">—</span>';
      if (e.is_emulated) spHtml = '<span class="muted">n/a (emul)</span>';
      else if (isFiniteNum(e.speedup_vs_bf16)) spHtml = '<span class="' + (e.speedup_vs_bf16 >= 1.05 ? "pos" : "neutral") + '">' + e.speedup_vs_bf16.toFixed(2) + '×</span>';

      let utilHtml = '<span class="muted">—</span>';
      if (e.is_emulated) utilHtml = '<span class="warn-txt">emul</span>';
      else if (isFiniteNum(e.roofline_util_pct)) utilHtml = e.roofline_util_pct.toFixed(1) + '%' + (e.roofline_regime ? '<span class="sub-cell">' + esc(e.roofline_regime) + '</span>' : '');

      let hbmDelta = "";
      if (isFiniteNum(e.hbm_saved_gib) && e.peak_hbm_gib > 0 && Math.abs(e.hbm_saved_gib) >= 0.005) {{
        const sign = e.hbm_saved_gib > 0 ? "-" : "+";
        const cls = e.hbm_saved_gib > 0 ? "pos" : "neg";
        hbmDelta = '<span class="sub-cell ' + cls + '">' + sign + Math.abs(e.hbm_saved_gib).toFixed(2) + ' GiB</span>';
      }}

      const dlMean = isFiniteNum(e.loss_mean_rel_delta_pct) ? (e.loss_mean_rel_delta_pct >= 0 ? "+" : "") + e.loss_mean_rel_delta_pct.toFixed(3) + "%" : "—";
      const dlS1 = isFiniteNum(e.step1_loss_rel_delta_pct) ? "s1 " + (e.step1_loss_rel_delta_pct >= 0 ? "+" : "") + e.step1_loss_rel_delta_pct.toFixed(3) + "%" : "";
      const gcMin = isFiniteNum(e.grad_cosine_sim_min) ? e.grad_cosine_sim_min.toFixed(5) : "—";
      const gl2 = isFiniteNum(e.grad_l2_rel_err) ? "L2 " + e.grad_l2_rel_err.toFixed(4) : "";

      let fbHtml = '<span class="fb-clean">0</span>';
      if (e.fallback_events && e.fallback_events.length) {{
        const cls = e.unexpected_fallback_count > 0 ? "fb-unexp" : "fb-exp";
        const lbl = e.unexpected_fallback_count > 0 ? e.fallback_events.length + " UNEXP" : e.fallback_events.length + " exp";
        const items = e.fallback_events.map(function(ev) {{
          return "<li><strong>" + esc(ev.kind || "fallback") + "</strong> <span class='muted'>(expected=" + esc(ev.expected || "true") + ")</span>: " + esc(ev.reason || "") + "</li>";
        }}).join("");
        fbHtml = '<details class="fb-details"><summary class="fb-badge ' + cls + '">' + esc(lbl) + '</summary><ul class="fb-list">' + items + '</ul></details>';
      }}

      let stHtml = '<span class="tag cliff">CLIFF</span>';
      if (!e.digest_parity_ok) stHtml = '<span class="tag cliff">DIGEST ERR</span>';
      else if (e.unanchored) stHtml = '<span class="tag emul" title="BF16 eager anchor OOMd; memory-unlock run without BF16 parity metrics">UNANCHORED</span>';
      else if (e.effective_within_budget) stHtml = '<span class="tag pass">PASS</span>';
      else if (e.silent_grad_rotation) stHtml = '<span class="tag cliff" title="Loss delta passed, but LoRA gradient cosine dropped below threshold">ROTATED</span>';

      const winMark = e.is_recommended ? '<span class="win-pill">WINNER</span>' : '';
      const rowCls = e.is_recommended ? "row-winner" : (e.is_emulated ? "row-emul" : "");
      return '<tr class="' + rowCls + '">'
        + '<td><code>' + esc(e.regime) + '</code>' + winMark + '<span class="sub-cell">' + esc(e.gpu_sku) + ' · ' + esc(e.shape) + '</span></td>'
        + '<td><span class="mode-pill ' + modeCls + '">' + esc(e.precision_mode) + '</span></td>'
        + '<td class="num">' + esc(fmtTok(e.tok_s_median)) + '<span class="sub-cell">[' + esc(fmtTok(e.tok_s_p10)) + '–' + esc(fmtTok(e.tok_s_p90)) + ']</span></td>'
        + '<td class="num">' + spHtml + '</td>'
        + '<td class="num">' + utilHtml + '</td>'
        + '<td class="num">' + e.peak_hbm_gib.toFixed(2) + hbmDelta + '<div class="hbm-track"><span style="width:' + hbmPct.toFixed(1) + '%"></span></div></td>'
        + '<td class="num">' + esc(dlMean) + '<span class="sub-cell">' + esc(dlS1) + '</span></td>'
        + '<td class="num">' + esc(gcMin) + '<span class="sub-cell">' + esc(gl2) + '</span></td>'
        + '<td>' + fbHtml + '</td>'
        + '<td>' + stHtml + '</td></tr>';
    }}).join("");
  }}

  function renderKpisAndSnippet() {{
    const recs = getMatchingRecs();
    const rec = recs.length === 1 ? recs[0] : (recs.find(function(r) {{ return r.recommended_regime; }}) || recs[0] || null);
    const elWin = document.getElementById("kpi-winner");
    const elMode = document.getElementById("kpi-mode");
    const elSp = document.getElementById("kpi-speedup");
    const elHbm = document.getElementById("kpi-hbm");
    const elRoof = document.getElementById("kpi-roof");
    const elCos = document.getElementById("kpi-cos");
    const elSnip = document.getElementById("pcb-snippet");

    if (recs.length > 1) {{
      if (elWin) elWin.textContent = recs.length + " slices";
      if (elMode) elMode.textContent = "filter single SKU+shape for 1 winner";
      const bestSp = recs.reduce(function(m, r) {{ return isFiniteNum(r.speedup_vs_bf16) && r.speedup_vs_bf16 > m ? r.speedup_vs_bf16 : m; }}, 0);
      if (elSp) elSp.textContent = bestSp > 0 ? "up to " + bestSp.toFixed(2) + "×" : "—";
      if (elHbm) elHbm.textContent = "multi-slice";
      if (elRoof) elRoof.textContent = "multi-slice";
      if (elCos) elCos.textContent = "gate >= " + Number(BUDGET.grad_cosine_sim_min || 0.99).toFixed(3);
      if (elSnip) elSnip.textContent = JSON.stringify(recs.map(function(r) {{
        return {{ gpu: r.gpu_sku, model: r.model_id, shape: r.shape, recommended_regime: r.recommended_regime, comp_contract_snippet: r.comp_contract_snippet }};
      }}), null, 2);
      return;
    }}

    if (!rec || !rec.recommended_regime) {{
      if (elWin) elWin.textContent = "NONE";
      if (elMode) elMode.textContent = "mode: —";
      if (elSp) elSp.textContent = "—";
      if (elHbm) elHbm.textContent = "—";
      if (elRoof) elRoof.textContent = "—";
      if (elCos) elCos.textContent = "—";
      if (elSnip) elSnip.textContent = "// No passing native/mixed regime for selected slice.";
      return;
    }}
    if (elWin) elWin.textContent = rec.recommended_regime;
    if (elMode) elMode.textContent = "mode: " + rec.recommended_precision_mode + " (" + rec.comp_precision_regime + ")";
    if (elSp) elSp.textContent = isFiniteNum(rec.speedup_vs_bf16) ? rec.speedup_vs_bf16.toFixed(2) + "×" : "—";
    if (elHbm) elHbm.textContent = isFiniteNum(rec.hbm_saved_gib) && rec.hbm_saved_gib > 0 ? "-" + rec.hbm_saved_gib.toFixed(2) + " GiB" : (isFiniteNum(rec.recommended_peak_hbm_gib) ? rec.recommended_peak_hbm_gib.toFixed(2) + " GiB" : "—");
    if (elRoof) elRoof.textContent = isFiniteNum(rec.roofline_util_pct) ? rec.roofline_util_pct.toFixed(1) + "%" : "—";
    if (elCos) elCos.textContent = isFiniteNum(rec.grad_cosine_sim_min) ? rec.grad_cosine_sim_min.toFixed(5) : "—";
    if (elSnip) elSnip.textContent = JSON.stringify(rec.comp_contract_snippet, null, 2);
  }}

  const tooltip = document.getElementById("pcb-tooltip");
  function bindTooltips() {{
    if (!tooltip) return;
    document.querySelectorAll(".pcb-hover-target").forEach(function(node) {{
      node.addEventListener("mouseenter", function(ev) {{
        const reg = node.getAttribute("data-regime");
        const gpu = node.getAttribute("data-gpu");
        const shp = node.getAttribute("data-shape");
        const mod = node.getAttribute("data-model");
        const entry = ENTRIES.find(function(x) {{
          return x.regime === reg && x.gpu_name === gpu && x.shape === shp && x.model_id === mod;
        }});
        if (!entry) return;
        const rows = [
          ["Mode", entry.precision_mode + (entry.is_emulated ? " (probe only)" : "")],
          ["GPU / Shape", entry.gpu_sku + " · " + entry.shape],
          ["tok/s median", fmtTok(entry.tok_s_median) + " (" + fmtTok(entry.tok_s_p10) + "–" + fmtTok(entry.tok_s_p90) + ")"],
          ["Speedup", entry.is_emulated ? "n/a (emulated)" : (isFiniteNum(entry.speedup_vs_bf16) ? entry.speedup_vs_bf16.toFixed(2) + "×" : "—")],
          ["Roofline", isFiniteNum(entry.roofline_tok_s) ? fmtTok(entry.roofline_tok_s) + " (" + (entry.is_emulated ? "emul" : (isFiniteNum(entry.roofline_util_pct) ? entry.roofline_util_pct.toFixed(1) + "%" : "—")) + ")" : "—"],
          ["Peak HBM", entry.peak_hbm_gib.toFixed(2) + " GiB"],
          ["Mean ΔLoss", isFiniteNum(entry.loss_mean_rel_delta_pct) ? entry.loss_mean_rel_delta_pct.toFixed(4) + "%" : "—"],
          ["Grad Cos Min", isFiniteNum(entry.grad_cosine_sim_min) ? entry.grad_cosine_sim_min.toFixed(5) : "—"],
          ["Grad L2 Err", isFiniteNum(entry.grad_l2_rel_err) ? entry.grad_l2_rel_err.toFixed(4) : "—"],
          ["Fallbacks", String(entry.fallback_count) + (entry.unexpected_fallback_count ? " (" + entry.unexpected_fallback_count + " unexpected)" : "")],
          ["Budget", entry.effective_within_budget ? "PASS" : "CLIFF (" + (entry.budget_violations || []).join(", ") + ")"]
        ];
        tooltip.innerHTML = '<div class="tt-title">' + esc(entry.regime) + '</div><div class="tt-grid">'
          + rows.map(function(r) {{ return '<span class="tt-k">' + esc(r[0]) + '</span><span class="tt-v">' + esc(r[1]) + '</span>'; }}).join("")
          + '</div>';
        tooltip.style.display = "block";
        moveTooltip(ev);
      }});
      node.addEventListener("mousemove", moveTooltip);
      node.addEventListener("mouseleave", function() {{ tooltip.style.display = "none"; }});
    }});
  }}

  function moveTooltip(ev) {{
    if (!tooltip) return;
    const x = Math.min(window.innerWidth - 360, ev.clientX + 14);
    const y = Math.min(window.innerHeight - 260, ev.clientY + 14);
    tooltip.style.left = Math.max(8, x) + "px";
    tooltip.style.top = Math.max(8, y) + "px";
  }}

  function rerender() {{
    const list = getFiltered();
    const rEl = document.getElementById("pcb-roofline");
    const pEl = document.getElementById("pcb-pareto");
    const tEl = document.getElementById("pcb-tbody");
    if (rEl) rEl.innerHTML = renderRoofline(list);
    if (pEl) pEl.innerHTML = renderPareto(list);
    if (tEl) tEl.innerHTML = renderTable(list);
    renderKpisAndSnippet();
    bindTooltips();
  }}

  ["f-gpu", "f-model", "f-shape"].forEach(function(id) {{
    const el = document.getElementById(id);
    if (!el) return;
    el.addEventListener("change", function() {{
      const gpuEl = document.getElementById("f-gpu");
      const modelEl = document.getElementById("f-model");
      const shapeEl = document.getElementById("f-shape");
      state.gpu = (gpuEl || {{}}).value || "__ALL__";
      state.model = (modelEl || {{}}).value || "__ALL__";
      state.shape = (shapeEl || {{}}).value || "__ALL__";
      if (id !== "f-shape" && state.shape !== "__ALL__") {{
        const availShapes = ENTRIES.filter(function(e) {{
          return (state.gpu === "__ALL__" || e.gpu_name === state.gpu)
            && (state.model === "__ALL__" || e.model_id === state.model);
        }}).map(function(e) {{ return e.shape; }});
        if (availShapes.length && availShapes.indexOf(state.shape) === -1) {{
          state.shape = availShapes[0];
          if (shapeEl) shapeEl.value = state.shape;
        }}
      }}
      rerender();
    }});
  }});

  const emulCb = document.getElementById("f-emul");
  if (emulCb) {{
    emulCb.addEventListener("change", function() {{
      state.showEmul = !!emulCb.checked;
      rerender();
    }});
  }}

  document.querySelectorAll("[data-xmode]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      state.xMode = btn.getAttribute("data-xmode") || "tok_s";
      document.querySelectorAll("[data-xmode]").forEach(function(b) {{ b.classList.toggle("active", b === btn); }});
      rerender();
    }});
  }});

  document.querySelectorAll("[data-ymode]").forEach(function(btn) {{
    btn.addEventListener("click", function() {{
      state.yMode = btn.getAttribute("data-ymode") || "grad_cos";
      document.querySelectorAll("[data-ymode]").forEach(function(b) {{ b.classList.toggle("active", b === btn); }});
      rerender();
    }});
  }});

  const copyBtn = document.getElementById("pcb-copy");
  if (copyBtn) {{
    copyBtn.addEventListener("click", function() {{
      const txt = (document.getElementById("pcb-snippet") || {{}}).textContent || "";
      const markCopied = function() {{
        copyBtn.textContent = "Copied";
        setTimeout(function() {{ copyBtn.textContent = "Copy JSON"; }}, 1400);
      }};
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(txt).then(markCopied).catch(function() {{}});
      }} else {{
        try {{
          const ta = document.createElement("textarea");
          ta.value = txt;
          ta.style.position = "fixed";
          ta.style.opacity = "0";
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
          markCopied();
        }} catch (_err) {{}}
      }}
    }});
  }}

  bindTooltips();
}})();
</script>
</body>
</html>
"""


def main() -> None:
    p = argparse.ArgumentParser(description="Generate reports from precision-cliff JSONL")
    p.add_argument("jsonl", type=Path, nargs="+", help="One or more sweep JSONL files")
    p.add_argument("--md", type=Path, default=None)
    p.add_argument("--html", type=Path, default=None)
    p.add_argument("--comp-table", type=Path, default=None)
    p.add_argument("--contract", type=Path, default=None)
    args = p.parse_args()

    records: list[RunRecord] = []
    for path in args.jsonl:
        records.extend(load_records(path))

    md = render_markdown(records, contract_path=args.contract)
    if args.md:
        args.md.parent.mkdir(parents=True, exist_ok=True)
        args.md.write_text(md, encoding="utf-8")
    else:
        print(md)
    if args.html:
        args.html.parent.mkdir(parents=True, exist_ok=True)
        args.html.write_text(render_html(records, contract_path=args.contract), encoding="utf-8")
    if args.comp_table:
        args.comp_table.parent.mkdir(parents=True, exist_ok=True)
        args.comp_table.write_text(
            json.dumps(export_comp_table(records, contract_path=args.contract), indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
