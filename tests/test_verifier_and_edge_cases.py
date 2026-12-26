"""CPU-only adversarial probes for numerical fidelity and publication gates."""

import json
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from precision_cliff.harness import run_sweep
from precision_cliff.numerics import (
    compare_grad_snapshots,
    quantize_dequantize_e2m1_block16,
    quantize_dequantize_fp8_e4m3_rowwise,
    quantize_dequantize_int4_block32,
    relative_delta_pct,
)
from precision_cliff.regimes import (
    REGIME_SPECS,
    FallbackTracker,
    PrecisionLoRALinear,
    StrictFallbackError,
    chunked_linear_cross_entropy,
)
from precision_cliff.roofline import GPUS, MODEL_PRESETS, detect_gpu_key, estimate_step
from precision_cliff.verifier import verify

CONTRACT = Path(__file__).resolve().parents[1] / "contract" / "phase0_contract.json"


def test_saved_int4_rotates_only_step2_lora_a():
    torch.manual_seed(7)
    base = nn.Linear(32, 16)
    plain, compressed = [
        PrecisionLoRALinear(base, 4, 8, REGIME_SPECS[name], False)
        for name in ("fp8_frozen_base", "fp8_base_act_int4")
    ]
    compressed.load_state_dict(plain.state_dict())
    opt = torch.optim.SGD([*plain.parameters(), *compressed.parameters()], lr=0.01)
    for step in (1, 2):
        x = torch.full((8, 32), 0.7)
        x[:, 0] = 10
        opt.zero_grad()
        inputs = [x.clone().requires_grad_() for _ in range(2)]
        out = [layer(inp) for layer, inp in zip((plain, compressed), inputs)]
        torch.testing.assert_close(*out, rtol=0, atol=0)
        sum(t.square().mean() for t in out).backward()
        torch.testing.assert_close(inputs[0].grad, inputs[1].grad)
        torch.testing.assert_close(plain.lora_B.grad, compressed.lora_B.grad)
        grads = [{"A": m.lora_A.grad, "B": m.lora_B.grad} for m in (compressed, plain)]
        cosine = compare_grad_snapshots(*grads)["grad_cosine_sim_min"]
        if step == 1:
            assert not plain.lora_A.grad.any()
            assert cosine == pytest.approx(1)
        else:
            assert plain.lora_B.any() and plain.lora_A.grad.any()
            assert cosine < 0.99
        opt.step()


def test_fp8_unaligned_fallback(monkeypatch):
    monkeypatch.delenv("PRECISION_CLIFF_STRICT_FALLBACK", raising=False)
    layer = PrecisionLoRALinear(nn.Linear(17, 16), 2, 4, REGIME_SPECS["fp8_frozen_base"], True)
    x = torch.randn(16, 17)
    with pytest.raises(StrictFallbackError, match="fp8"):
        layer(x)
    monkeypatch.setenv("PRECISION_CLIFF_STRICT_FALLBACK", "0")
    tracker = FallbackTracker()
    layer = PrecisionLoRALinear(
        nn.Linear(17, 16), 2, 4, REGIME_SPECS["fp8_frozen_base"], True, tracker
    )
    assert torch.isfinite(layer(x)).all()
    layer(x)
    assert len(tracker.events) == 1
    assert tracker.events[0]["expected"] == "false"
    assert tracker.events[0]["kind"] == "fp8_mm_fallback"


def test_two_spike_logit_gradient():
    logits = torch.zeros(2, 128, requires_grad=True)
    with torch.no_grad():
        logits[0, 1] = 15
        logits[1, 1] = -5
        logits[1, 2] = 5
    F.cross_entropy(logits, torch.tensor([0, 2])).backward()
    grad = logits.grad
    assert (grad[0].abs() > 0.1).sum() == 2
    rounded = quantize_dequantize_fp8_e4m3_rowwise(grad)
    assert torch.isfinite(rounded).all()
    assert compare_grad_snapshots({"g": rounded}, {"g": grad})["grad_cosine_sim_min"] > 0.999
    torch.testing.assert_close(rounded[1], quantize_dequantize_fp8_e4m3_rowwise(grad[1]))


@pytest.mark.parametrize("mask_all", [False, True])
def test_chunked_masked_ce_and_gradient(mask_all):
    torch.manual_seed(12)
    hidden = torch.randn(2, 7, 8, requires_grad=True)
    weight = torch.randn(13, 8, requires_grad=True)
    labels = torch.randint(0, 13, (2, 7))
    labels[0, 1:6] = -100
    labels[1, 2::2] = -100
    if mask_all:
        labels.fill_(-100)
    actual = chunked_linear_cross_entropy(hidden, weight, labels, chunk_rows=3)
    logits = F.linear(hidden[:, :-1], weight).float().reshape(-1, 13)
    target = labels[:, 1:].reshape(-1)
    expected = F.cross_entropy(logits, target, reduction="sum") / (target != -100).sum().clamp_min(
        1
    )
    torch.testing.assert_close(actual, expected, rtol=torch.finfo(torch.float32).eps, atol=0)
    for a, b in zip(*(torch.autograd.grad(loss, (hidden, weight)) for loss in (actual, expected))):
        torch.testing.assert_close(a, b, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize(
    "quantize", [quantize_dequantize_int4_block32, quantize_dequantize_e2m1_block16]
)
def test_partial_blocks_never_share_scale_between_rows(quantize):
    x = torch.tensor([[1.0, 1.0], [1000.0, 1000.0]])
    torch.testing.assert_close(quantize(x)[0], x[0])


def test_grad_snapshot_coverage_and_finiteness():
    x = torch.ones(2)
    for candidate in ({"a": x}, {"a": x, "b": x[None]}, {"a": x, "b": x * torch.nan}):
        with pytest.raises(ValueError):
            compare_grad_snapshots(candidate, {"a": x, "b": x})


def test_e2m1_ties_round_to_even():
    values = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0])
    expected = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0])
    torch.testing.assert_close(
        quantize_dequantize_e2m1_block16(values, frobenius_rescale=False), expected
    )


def test_no_false_roofline_sku():
    assert detect_gpu_key("NVIDIA L40S") is None
    assert detect_gpu_key("Other Blackwell") is None
    t4 = estimate_step(gpu=GPUS["T4"], model=MODEL_PRESETS["tiny"], tokens=32, precision="bf16")
    assert t4["native_tensor_cores"] is False


@pytest.fixture(scope="module")
def controls(tmp_path_factory):
    path = tmp_path_factory.mktemp("controls") / "tiny.jsonl"
    run_sweep(
        model_id="tiny",
        regimes=["bf16_chunked_ce"],
        seq_lens=[8],
        batch_sizes=[1],
        lora_r=4,
        lora_alpha=8,
        warmup_steps=0,
        measure_steps=2,
        repeats=2,
        seed=7,
        out_path=path,
        resume=False,
        device_str="cpu",
        contract_path=CONTRACT,
    )
    assert verify(path, CONTRACT) == 2
    return path.read_text().splitlines()


@pytest.fixture
def rows(controls):
    return [json.loads(line) for line in controls]


def check(tmp_path, rows, contract=CONTRACT):
    path = tmp_path / "log.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return verify(path, contract)


def test_verifier_uses_contract_and_both_steps(tmp_path, rows):
    anchor, candidate = rows
    assert check(tmp_path, [candidate, anchor]) == 2
    assert anchor["notes"]["gradient_steps"][1]["num_params_compared"] == 56
    candidate["notes"]["gradient_steps"][1]["grad_cosine_sim_min"] = 0.99
    candidate["grad_cosine_sim_min"] = 0.99
    assert check(tmp_path, rows) == 2
    contract = json.loads(CONTRACT.read_text())
    contract["precision_budget"]["grad_cosine_sim_min"] = 0.999
    custom = tmp_path / "contract.json"
    custom.write_text(json.dumps(contract))
    with pytest.raises(ValueError, match="step 2 grad_cosine"):
        check(tmp_path, rows, custom)


@pytest.mark.parametrize(
    "field,value",
    [
        ("batch_digest_sha256", "a" * 64),
        ("measure_steps", 1),
        ("repeats", True),
        ("status", "skipped"),
        ("git_sha", ""),
        ("within_budget", False),
        ("step1_loss", float("nan")),
        ("loss_mean", float("inf")),
        ("step1_loss_rel_delta_pct", -0.2),
        ("loss_mean_rel_delta_pct", 1e-9),
        ("grad_cosine_sim_min", 0.999),
        ("grad_l2_rel_err", -1),
        ("precision_mode", "native"),
        ("fallback_events", [{}]),
        ("notes", {}),
        ("roofline_tok_s", 1),
        ("lora_r", 8),
        ("schema_version", 99),
    ],
)
def test_bad_or_inconsistent_field(tmp_path, rows, field, value):
    rows[1][field] = value
    with pytest.raises(ValueError, match="line 2"):
        check(tmp_path, rows)


@pytest.mark.parametrize("field", ["step1_loss", "loss_mean"])
@pytest.mark.parametrize("factor", [1.005000001, 0.994999999])
def test_unrounded_loss_gate(tmp_path, rows, field, factor):
    anchor, candidate = rows
    candidate[field] = anchor[field] * factor
    candidate[field + "_rel_delta_pct"] = relative_delta_pct(candidate[field], anchor[field])
    with pytest.raises(ValueError, match="exceeds budget"):
        check(tmp_path, rows)
    candidate[field + "_rel_delta_pct"] = 0
    with pytest.raises(ValueError, match="inconsistent"):
        check(tmp_path, rows)


@pytest.mark.parametrize("idx", [0, 1])
@pytest.mark.parametrize(
    "metric,value", [("grad_cosine_sim_min", 0.98999999), ("grad_l2_rel_err", 0.15000001)]
)
def test_step_gate_despite_perfect_summary(tmp_path, rows, idx, metric, value):
    rows[1]["notes"]["gradient_steps"][idx][metric] = value
    with pytest.raises(ValueError, match=f"step {idx + 1} {metric}"):
        check(tmp_path, rows)


def test_verifier_rejects_bad_anchors_and_coverage(tmp_path, rows):
    anchor, candidate = rows
    for invalid in (
        [],
        [candidate],
        [anchor, anchor],
        [{**anchor, "loss_mean_rel_delta_pct": 0.01}],
    ):
        with pytest.raises(ValueError):
            check(tmp_path, invalid)
    for patch in (
        {"seed": 3},
        {"step2_lora_B_nonzero": False},
        {"gradient_steps": candidate["notes"]["gradient_steps"][:1]},
    ):
        with pytest.raises(ValueError):
            check(tmp_path, [anchor, {**candidate, "notes": {**candidate["notes"], **patch}}])
    del candidate["fallback_events"]
    with pytest.raises(ValueError, match="schema"):
        check(tmp_path, rows)


@pytest.mark.parametrize("content", ['{"x":1,"x":2}', '{"step1_loss":', "null", "[]", "\n"])
def test_malformed_jsonl(tmp_path, content):
    path = tmp_path / "bad.jsonl"
    path.write_text(content)
    with pytest.raises(ValueError, match="line 1"):
        verify(path, CONTRACT)


def test_cuda_metadata_and_emulation(tmp_path, rows):
    # Metadata-only fixtures, no device access.
    for row in rows:
        row.update(
            gpu_name="NVIDIA A100",
            device_type="cuda",
            compute_cap="sm_80",
            precision_mode="native",
            peak_hbm_gib=1,
            fallback_events=[],
        )
    anchor, candidate = rows
    assert check(tmp_path, rows) == 2
    with pytest.raises(ValueError, match="peak_hbm"):
        check(tmp_path, [{**anchor, "peak_hbm_gib": 0}])
    candidate.update(regime="fp8_frozen_base")
    with pytest.raises(ValueError, match="FP8"):
        check(tmp_path, rows)
    candidate["fallback_events"] = [{"kind": "fp8_emulation", "expected": "true", "reason": "SM80"}]
    with pytest.raises(ValueError, match="precision_mode"):
        check(tmp_path, rows)
    candidate["precision_mode"] = "emulated"
    assert check(tmp_path, rows) == 2
    for row in rows:
        row.update(gpu_name="NVIDIA H100", compute_cap="sm_90")
    candidate.update(precision_mode="mixed", fallback_events=[])
    assert check(tmp_path, rows) == 2
    candidate.update(regime="fp4_e2m1_adjoint", precision_mode="native")
    with pytest.raises(ValueError, match="FP4"):
        check(tmp_path, rows)


def test_fp4_adjoint_only_changes_frozen_backward():
    torch.manual_seed(9)
    base = nn.Linear(16, 16)
    fp8, fp4 = [
        PrecisionLoRALinear(base, 2, 4, REGIME_SPECS[name], False)
        for name in ("fp8_base_act_int4", "fp4_e2m1_adjoint")
    ]
    fp4.load_state_dict(fp8.state_dict())
    x = torch.randn(3, 16, requires_grad=True)
    dy = torch.randn_like(x)
    torch.testing.assert_close(fp8(x), fp4(x), rtol=0, atol=0)
    for layer, quantize in (
        (fp4, quantize_dequantize_e2m1_block16),
        (fp8, quantize_dequantize_fp8_e4m3_rowwise),
    ):
        (dx,) = torch.autograd.grad(layer(x), x, dy)
        torch.testing.assert_close(dx, dy @ quantize(layer.weight))


def test_chunked_ce_does_not_retain_vocab_logits():
    hidden = torch.randn(2, 9, 4, requires_grad=True)
    weight = torch.randn(23, 4)
    labels = torch.randint(0, 23, (2, 9))
    saved = []

    def pack(tensor):
        saved.append(tensor.shape)
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        loss = chunked_linear_cross_entropy(hidden, weight, labels, chunk_rows=2)
    assert not any(len(shape) == 2 and shape[1] == 23 for shape in saved)
    loss.backward()
    assert hidden.grad.isfinite().all()


def test_tiny_sweep_step2_cliff(tmp_path):
    path = tmp_path / "cliff.jsonl"
    _, candidate = run_sweep(
        model_id="tiny",
        regimes=["fp8_base_act_int4"],
        seq_lens=[8],
        batch_sizes=[1],
        lora_r=8,
        lora_alpha=16,
        warmup_steps=0,
        measure_steps=2,
        repeats=1,
        seed=1337,
        out_path=path,
        resume=False,
        device_str="cpu",
        contract_path=CONTRACT,
    )
    first, second = candidate.notes["gradient_steps"]
    assert abs(candidate.loss_mean_rel_delta_pct) < 0.5
    assert first["grad_cosine_sim_min"] >= 0.990 > second["grad_cosine_sim_min"]
    assert candidate.within_budget is False
    with pytest.raises(ValueError, match="step 2 grad_cosine"):
        verify(path, CONTRACT)
