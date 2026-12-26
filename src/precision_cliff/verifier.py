"""Fail-closed publication checks for precision-cliff sweep JSONL."""

from __future__ import annotations

import argparse
import json
import math
import re
import statistics
from dataclasses import fields
from datetime import datetime, timedelta
from pathlib import Path

from precision_cliff.numerics import relative_delta_pct
from precision_cliff.roofline import GPUS, detect_gpu_key
from precision_cliff.schema import RunRecord

FIELDS = {f.name for f in fields(RunRecord)}
PARITY = (
    "git_sha",
    "device_type",
    "gpu_name",
    "compute_cap",
    "lora_r",
    "warmup_steps",
    "measure_steps",
    "repeats",
    "batch_digest_sha256",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _number(data, key):
    value = data.get(key)
    _require(type(value) in (int, float) and math.isfinite(value), f"invalid {key}")
    return value


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if isinstance(value, float):
            _require(math.isfinite(value), f"non-finite {key}")
        _require(key not in result, f"duplicate JSON key {key}")
        result[key] = value
    return result


def _check_mode(row):
    cuda = row.device_type == "cuda"
    cap = row.compute_cap
    if cuda:
        _require(re.fullmatch(r"sm_[1-9][0-9]{1,2}", cap), "invalid CUDA compute_cap")
        _require(row.gpu_name not in ("CPU", "Apple-MPS"), "invalid CUDA gpu_name")
        sku = detect_gpu_key(row.gpu_name)
        _require(not sku or GPUS[sku].sm == cap, "GPU and compute_cap disagree")
        _require(row.peak_hbm_gib > 0, "CUDA requires positive peak_hbm_gib")
        _require(int(cap[3:]) >= 80, "CUDA BF16 control requires SM80+")
    else:
        _require(
            row.device_type in ("cpu", "mps")
            and cap == row.device_type
            and row.gpu_name == {"cpu": "CPU", "mps": "Apple-MPS"}[row.device_type]
            and row.peak_hbm_gib == 0,
            "inconsistent device metadata",
        )

    _require(isinstance(row.fallback_events, list), "invalid fallback_events")
    kinds = set()
    unexpected = False
    for event in row.fallback_events:
        _require(
            isinstance(event, dict)
            and event.get("expected") in ("true", "false")
            and all(isinstance(event.get(k), str) and event[k].strip() for k in ("kind", "reason")),
            "invalid fallback event",
        )
        kinds.add(event["kind"])
        unexpected |= event["expected"] == "false"

    if row.regime == "bf16_eager" and cuda:
        _require(not kinds, "unexpected fallback in bf16_eager")
    if row.regime.startswith("fp4"):
        allowed_modes = ("emulated",)
        _require("fp4_adjoint_emulation" in kinds, "missing FP4 emulation event")
    elif row.regime.startswith("fp8"):
        if kinds & {"fp8_emulation", "fp8_mm_fallback", "fp8_scaled_mm_fallback", "fp8_shape_unaligned"}:
            allowed_modes = ("emulated",)
        else:
            _require(cuda and int(cap[3:]) >= 89, "missing FP8 emulation event")
            if row.regime == "fp8_frozen_base" and not unexpected:
                allowed_modes = ("native", "mixed")
            else:
                allowed_modes = ("mixed",)
    elif not cuda:
        _require("fp32_control" in kinds, "missing FP32 control event")
        allowed_modes = ("emulated",)
    else:
        mode = "mixed" if unexpected else "native"
        if mode == "native":
            _require(
                kinds <= {"chunked_ce_fallback"} and (not kinds or row.regime == "bf16_chunked_ce"),
                "fallback contradicts native",
            )
        allowed_modes = (mode,)
    _require(row.precision_mode in allowed_modes, f"precision_mode must be in {allowed_modes}")
    if (
        row.roofline_tok_s is not None
        or row.roofline_util_pct is not None
        or row.roofline_regime is not None
    ):
        _require(
            row.precision_mode == "native"
            and row.roofline_regime in ("compute-bound", "memory-bound")
            and _number(vars(row), "roofline_tok_s") > 0
            and _number(vars(row), "roofline_util_pct") >= 0,
            "invalid roofline attribution",
        )


def _check_record(data, contract):
    _require(isinstance(data, dict), "expected JSON object")
    _require(data.keys() == FIELDS, f"schema field mismatch {sorted(data.keys() ^ FIELDS)}")
    row = RunRecord.from_dict(data)
    for k in ("timestamp_utc", "git_sha", "model_id", "regime", "compute_cap", "gpu_name"):
        _require(isinstance(data[k], str) and data[k].strip(), f"invalid {k}")
    _require(
        datetime.fromisoformat(row.timestamp_utc).utcoffset() == timedelta(0),
        "invalid timestamp_utc",
    )
    _require(
        type(row.schema_version) is int and row.schema_version == contract["schema_version"],
        "invalid schema_version",
    )
    _require(row.status == "measured" and row.error_message is None, "not a measured record")
    _require(row.regime in contract["regimes"], "unknown regime")
    _require(
        row.git_sha == "nogit" or re.fullmatch("[0-9a-f]{4,40}", row.git_sha), "invalid git_sha"
    )
    for k in ("seq_len", "batch_size", "lora_r", "warmup_steps", "measure_steps", "repeats"):
        _require(
            type(data[k]) is int and data[k] >= (0 if k == "warmup_steps" else 1), f"invalid {k}"
        )
    _require(row.measure_steps >= 2 and row.seq_len >= 2, "need two steps and shifted tokens")
    _require(
        isinstance(row.batch_digest_sha256, str)
        and re.fullmatch("[0-9a-f]{64}", row.batch_digest_sha256),
        "invalid batch_digest_sha256",
    )
    for k in (
        "step1_loss",
        "loss_mean",
        "tok_s_p10",
        "tok_s_median",
        "tok_s_p90",
        "step_ms_median",
    ):
        _require(_number(data, k) > 0, f"nonpositive {k}")
    _require(row.tok_s_p10 <= row.tok_s_median <= row.tok_s_p90, "unordered throughput quantiles")
    _number(data, "peak_hbm_gib")
    _check_mode(row)
    notes = row.notes
    _require(isinstance(notes, dict) and type(notes.get("seed")) is int, "missing notes or seed")
    _require(_number(notes, "lora_alpha") > 0 and _number(notes, "lr") > 0, "invalid LoRA settings")
    return row


def _check_comparison(row, anchor, budget):
    for k in PARITY:
        _require(getattr(row, k) == getattr(anchor, k), f"{k} differs from bf16_eager")
    for k in ("seed", "lora_alpha", "lr"):
        _require(row.notes[k] == anchor.notes[k], f"{k} differs from bf16_eager")
    for name in ("step1_loss", "loss_mean"):
        delta = relative_delta_pct(getattr(row, name), getattr(anchor, name))
        reported = _number(vars(row), name + "_rel_delta_pct")
        _require(reported == delta, f"inconsistent {name} delta")
        _require(
            abs(delta) <= _number(budget, name + "_max_rel_delta_pct"), f"{name} exceeds budget"
        )

    steps = row.notes.get("gradient_steps")
    _require(
        isinstance(steps, list) and len(steps) == 2, "missing gradient_steps for steps 1 and 2"
    )
    _require(row.notes.get("step2_lora_B_nonzero") is True, "no nonzero step 2 lora_B")
    counts = []
    for i, metrics in enumerate(steps, 1):
        _require(isinstance(metrics, dict), f"invalid step {i} metrics")
        count = _number(metrics, "num_params_compared")
        _require(count >= 2 and count % 2 == 0, "invalid LoRA parameter count")
        counts.append(count)
        low = _number(metrics, "grad_cosine_sim_min")
        mean = _number(metrics, "grad_cosine_sim_mean")
        err = _number(metrics, "grad_l2_rel_err")
        _require(
            _number(budget, "grad_cosine_sim_min") <= low <= mean <= 1,
            f"step {i} grad_cosine_sim_min outside budget or range",
        )
        _require(
            0 <= err <= _number(budget, "grad_l2_rel_err_max"),
            f"step {i} grad_l2_rel_err outside budget",
        )
        if row is anchor:
            _require(low == mean == 1 and err == 0, "bf16_eager must have identity gradients")
    _require(
        counts[0] == counts[1] == anchor.notes["gradient_steps"][0]["num_params_compared"],
        "gradient coverage mismatch",
    )
    for key, aggregate in (
        ("grad_cosine_sim_min", min),
        ("grad_cosine_sim_mean", statistics.mean),
        ("grad_l2_rel_err", max),
    ):
        _require(_number(vars(row), key) == aggregate(s[key] for s in steps), f"inconsistent {key}")
    _require(row.within_budget is True, "within_budget must be true")


def verify(jsonl: Path, contract_path: Path) -> int:
    """Return the verified row count, or raise with the first failing line."""
    source = "contract"
    try:
        contract = json.loads(contract_path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        _require(
            isinstance(contract, dict)
            and contract.get("schema_version") == 1
            and isinstance(contract.get("regimes"), list)
            and isinstance(contract.get("precision_budget"), dict),
            "invalid phase 0 contract",
        )
        groups = {}
        with jsonl.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                source = f"line {line_no}"
                row = _check_record(json.loads(line, object_pairs_hook=_unique), contract)
                group = groups.setdefault((row.model_id, row.seq_len, row.batch_size), {})
                _require(row.regime not in group, f"duplicate {row.regime} cell")
                group[row.regime] = (source, row)
        source = "JSONL"
        _require(groups, "empty sweep")
        for key, group in groups.items():
            source = next(iter(group.values()))[0]
            _require("bf16_eager" in group, f"{key} missing bf16_eager")
            source, anchor = group["bf16_eager"]
            _check_comparison(anchor, anchor, contract["precision_budget"])
            for source, row in group.values():
                if row is not anchor:
                    _check_comparison(row, anchor, contract["precision_budget"])
        return sum(map(len, groups.values()))
    except (ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{source}: {exc}") from exc


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jsonl", type=Path)
    parser.add_argument("--contract", type=Path, default=Path("contract/phase0_contract.json"))
    args = parser.parse_args()
    try:
        count = verify(args.jsonl, args.contract)
    except (OSError, ValueError) as exc:
        parser.exit(1, f"FAIL: {exc}\n")
    print(f"PASS: {count} measured records")


if __name__ == "__main__":
    main()
