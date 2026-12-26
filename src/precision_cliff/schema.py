"""Strict result record schema and crash-safe JSONL persistence."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SweepKey:
    model_id: str
    regime: str
    seq_len: int
    batch_size: int
    lora_r: int

    def as_tuple(self) -> tuple[str, str, int, int, int]:
        return (self.model_id, self.regime, self.seq_len, self.batch_size, self.lora_r)


@dataclass
class RunRecord:
    schema_version: int
    timestamp_utc: str
    git_sha: str
    status: str  # "measured" | "error" | "skipped"
    model_id: str
    regime: str
    precision_mode: str  # "native" | "emulated" | "mixed"
    gpu_name: str
    compute_cap: str
    device_type: str  # "cuda" | "mps" | "cpu"
    seq_len: int
    batch_size: int
    lora_r: int
    warmup_steps: int
    measure_steps: int
    repeats: int
    batch_digest_sha256: str
    tok_s_median: float
    tok_s_p10: float
    tok_s_p90: float
    step_ms_median: float
    peak_hbm_gib: float
    roofline_tok_s: float | None = None
    roofline_util_pct: float | None = None
    roofline_regime: str | None = None
    step1_loss: float = 0.0
    loss_mean: float = 0.0
    step1_loss_rel_delta_pct: float | None = None
    loss_mean_rel_delta_pct: float | None = None
    grad_cosine_sim_mean: float | None = None
    grad_cosine_sim_min: float | None = None
    grad_l2_rel_err: float | None = None
    within_budget: bool | None = None
    fallback_events: list[dict[str, str]] = field(default_factory=list)
    error_message: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    def key(self) -> SweepKey:
        return SweepKey(
            model_id=self.model_id,
            regime=self.regime,
            seq_len=self.seq_len,
            batch_size=self.batch_size,
            lora_r=self.lora_r,
        )

    def to_json(self) -> str:
        return json.dumps(asdict(self), sort_keys=True, allow_nan=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunRecord:
        return cls(**data)


def load_records(path: Path) -> list[RunRecord]:
    if not path.exists():
        return []
    out: list[RunRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(RunRecord.from_dict(json.loads(line)))
    return out


def append_record(path: Path, record: RunRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(record.to_json() + "\n")
        fh.flush()


def completed_keys(path: Path) -> set[tuple[str, str, int, int, int]]:
    return {
        r.key().as_tuple()
        for r in load_records(path)
        if r.status == "measured"
    }
