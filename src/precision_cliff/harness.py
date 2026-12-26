"""End-to-end LoRA SFT precision-cliff sweep harness (tiny offline Tier-0 + HF GPU)."""

from __future__ import annotations

import argparse
import contextlib
import gc
import json
import os
import statistics
import subprocess
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from precision_cliff.numerics import (
    batch_digest_sha256,
    compare_grad_snapshots,
    relative_delta_pct,
)
from precision_cliff.regimes import (
    ALL_REGIMES,
    REGIME_SPECS,
    FallbackTracker,
    apply_precision_lora,
    chunked_linear_cross_entropy,
    detect_native_fp8_config,
    int4_saved_activations_context,
    make_optimizer,
    maybe_compile_step,
)
from precision_cliff.roofline import GPUS, MODEL_PRESETS, ModelSpec, detect_gpu_key, estimate_step
from precision_cliff.schema import RunRecord, append_record, completed_keys

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * rms).to(x.dtype) * self.weight


class _TinyBlock(nn.Module):
    """Minimal SwiGLU transformer block with standard q/k/v/o + gate/up/down projection names."""

    def __init__(self, hidden: int, inter: int, n_heads: int = 4) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.norm1 = _RMSNorm(hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.o_proj = nn.Linear(hidden, hidden, bias=False)
        self.norm2 = _RMSNorm(hidden)
        self.gate_proj = nn.Linear(hidden, inter, bias=False)
        self.up_proj = nn.Linear(hidden, inter, bias=False)
        self.down_proj = nn.Linear(inter, hidden, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, h = x.shape
        h1 = self.norm1(x)
        q = self.q_proj(h1).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(h1).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(h1).view(b, s, self.n_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, h)
        x = x + self.o_proj(attn)
        h2 = self.norm2(x)
        mlp = self.down_proj(F.silu(self.gate_proj(h2)) * self.up_proj(h2))
        return x + mlp


class TinyCausalLM(nn.Module):
    """Offline 4-layer SwiGLU CausalLM for $0 Tier-0 parity and regression tests."""

    def __init__(self, layers: int = 4, hidden: int = 256, inter: int = 768, vocab: int = 4096) -> None:
        super().__init__()
        self.embed = nn.Embedding(vocab, hidden)
        self.layers = nn.ModuleList([_TinyBlock(hidden, inter) for _ in range(layers)])
        self.norm = _RMSNorm(hidden)
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        self.vocab_size = vocab

    def forward_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


def _git_sha() -> str:
    env_sha = os.environ.get("PRECISION_CLIFF_GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):
        return "nogit"


def _device_info(device: torch.device) -> tuple[str, str]:
    if device.type == "cuda" and torch.cuda.is_available():
        name = torch.cuda.get_device_name(device)
        cap = torch.cuda.get_device_capability(device)
        return name, f"sm_{cap[0]}{cap[1]}"
    if device.type == "mps":
        return "Apple-MPS", "mps"
    return "CPU", "cpu"


def _make_batches(
    *,
    num_steps: int,
    batch_size: int,
    seq_len: int,
    vocab_size: int,
    seed: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    batches: list[tuple[torch.Tensor, torch.Tensor]] = []
    for _ in range(num_steps):
        ids = torch.randint(0, vocab_size, (batch_size, seq_len), generator=g, dtype=torch.long)
        batches.append((ids, ids.clone()))
    return batches


def _build_base_model(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> tuple[nn.Module, int, ModelSpec, bool]:
    """Return (model, vocab_size, model_spec, is_hf)."""
    torch.manual_seed(seed)
    if model_id == "tiny":
        spec = MODEL_PRESETS["tiny"]
        m = TinyCausalLM(spec.layers, spec.hidden, spec.inter, spec.vocab).to(device=device, dtype=dtype)
        return m, spec.vocab, spec, False

    from transformers import AutoModelForCausalLM  # type: ignore

    m = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to(device=device)
    m.config.use_cache = False
    cfg = m.config
    spec = ModelSpec(
        name=model_id,
        layers=int(cfg.num_hidden_layers),
        hidden=int(cfg.hidden_size),
        inter=int(cfg.intermediate_size),
        vocab=int(cfg.vocab_size),
    )
    return m, int(cfg.vocab_size), spec, True


def _compute_loss(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    *,
    is_hf: bool,
    use_chunked_ce: bool,
    tracker: FallbackTracker,
) -> torch.Tensor:
    if is_hf:
        if use_chunked_ce and hasattr(model, "model") and hasattr(model, "lm_head"):
            hidden = model.model(input_ids=input_ids, use_cache=False).last_hidden_state
            return chunked_linear_cross_entropy(hidden, model.lm_head.weight, labels, tracker=tracker)
        if use_chunked_ce:
            tracker.record("chunked_ce_fallback", "Unsupported HF head, using full CE", expected=False)
        return model(input_ids=input_ids, labels=labels, use_cache=False).loss

    assert isinstance(model, TinyCausalLM)
    hidden = model.forward_hidden(input_ids)
    if use_chunked_ce:
        return chunked_linear_cross_entropy(hidden, model.lm_head.weight, labels, chunk_rows=64, tracker=tracker)
    logits = F.linear(hidden[:, :-1, :], model.lm_head.weight).float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, 1:].reshape(-1))


def _flush_l2(device: torch.device) -> None:
    if device.type == "cuda":
        # Best-effort eviction, outside both timing and peak allocation sampling.
        props = torch.cuda.get_device_properties(device)
        size = max(64 * 1024**2, 2 * getattr(props, "L2_cache_size", 0))
        buf = torch.empty(size, dtype=torch.uint8, device=device)
        buf.zero_()
        del buf


def run_single_regime(
    *,
    model_id: str,
    regime: str,
    seq_len: int,
    batch_size: int,
    lora_r: int,
    lora_alpha: float,
    warmup_steps: int,
    measure_steps: int,
    repeats: int,
    seed: int,
    device: torch.device,
    batches: list[tuple[torch.Tensor, torch.Tensor]],
    batch_digest: str,
    ref_state: dict[str, Any] | None,
    budget: dict[str, float],
    lr: float = 1e-4,
    optimizer_name: str = "adamw",
    use_cuda_graph: bool = False,
    release_base_weight: bool = True,
    allow_unanchored: bool = False,
) -> tuple[RunRecord, dict[str, Any]]:
    if seq_len < 2 or warmup_steps < 0 or repeats < 1:
        raise ValueError("Need shifted tokens, nonnegative warmup and at least one repeat")
    if measure_steps < 2:
        raise ValueError("At least two measurement steps are required for LoRA gradients")
    if any(x.shape != (batch_size, seq_len) or y.shape != x.shape for x, y in batches):
        raise ValueError("Batch shape mismatch")
    if len(batches) < measure_steps or batch_digest_sha256(batches[:measure_steps]) != batch_digest:
        raise ValueError("Batch digest mismatch with supplied batches")
    if regime != "bf16_eager":
        if ref_state is None:
            if not allow_unanchored:
                raise ValueError("Missing or mismatched bf16_eager batch digest")
        elif ref_state["batch_digest"] != batch_digest:
            raise ValueError("Missing or mismatched bf16_eager batch digest")

    spec = REGIME_SPECS[regime]
    tracker = FallbackTracker()
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    gpu_name, compute_cap = _device_info(device)
    if device.type == "cuda" and torch.cuda.get_device_capability(device) < (8, 0):
        raise ValueError("The BF16 anchor requires a CUDA device with SM80 or newer")
    fp8_scaling_mode, _ = detect_native_fp8_config(device)

    model: nn.Module | None = None
    opt: torch.optim.Optimizer | None = None
    trainable: list[tuple[str, nn.Parameter]] | None = None
    loss_fn: Any = None
    _loss_fn: Any = None
    cuda_graph: torch.cuda.CUDAGraph | None = None
    static_inp: torch.Tensor | None = None
    static_lbl: torch.Tensor | None = None
    try:
        model, _vocab, model_spec, is_hf = _build_base_model(model_id, device, dtype, seed)
        model, precision_mode = apply_precision_lora(
            model,
            spec=spec,
            lora_r=lora_r,
            lora_alpha=lora_alpha,
            target_suffixes=LORA_TARGETS,
            tracker=tracker,
            seed=seed,
            release_base_weight=release_base_weight,
        )
        model.train()
        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        can_cuda_graph = (
            use_cuda_graph
            and device.type == "cuda"
            and batch_size == 1
            and regime != "bf16_eager"
            and not spec.use_compile
        )
        opt = make_optimizer(
            [p for _, p in trainable],
            lr=lr,
            use_fused=spec.use_fused_adamw,
            device=device,
            tracker=tracker,
            optimizer_name=optimizer_name,
            capturable=can_cuda_graph,
        )

        def _loss_fn(inp: torch.Tensor, lbl: torch.Tensor) -> torch.Tensor:
            assert model is not None
            with int4_saved_activations_context(
                model,
                enabled=(spec.act_compress == "int4_block32"),
                working_dtype=dtype,
                min_numel=32768,
            ):
                return _compute_loss(
                    model, inp, lbl, is_hf=is_hf, use_chunked_ce=spec.use_chunked_ce, tracker=tracker
                )

        compile_mode = "reduce-overhead" if (use_cuda_graph and batch_size == 1 and spec.use_compile) else "default"
        loss_fn = maybe_compile_step(
            _loss_fn, enable=spec.use_compile, device=device, tracker=tracker, mode=compile_mode
        )

        # Phase A: Deterministic numerical fidelity pass (steps 1 & 2 grads + N-step loss mean).
        # Also triggers lazy compilation before warmup and timed samples.
        losses: list[float] = []
        snapshots: list[dict[str, torch.Tensor]] = []
        step2_b_nonzero = False

        for step_idx in range(measure_steps):
            inp_cpu, lbl_cpu = batches[step_idx]
            inp = inp_cpu.to(device, non_blocking=True)
            lbl = lbl_cpu.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(inp, lbl)
            loss.backward()
            if step_idx < 2:
                if any(p.grad is None for _, p in trainable):
                    raise ValueError("Missing trainable LoRA gradient")
                grads = {n: p.grad.detach().to("cpu", torch.float32, copy=True) for n, p in trainable}
                snapshots.append(grads)
                if step_idx == 1:
                    active = [p.detach().any() for n, p in trainable if n.endswith("lora_B")]
                    step2_b_nonzero = bool(torch.stack(active).all())
                    if not step2_b_nonzero or not any(
                        g.any() for n, g in grads.items() if n.endswith("lora_A")
                    ):
                        raise ValueError("Step 2 requires updated LoRA B and nonzero A gradients")
            opt.step()
            losses.append(float(loss.detach().float().item()))
            del loss, inp, lbl

        # Phase B: Timed throughput repeats after warmup (L2 flushed between repeats on CUDA).
        cuda_graph_active = False

        if can_cuda_graph:
            try:
                static_inp = batches[0][0].to(device).clone()
                static_lbl = batches[0][1].to(device).clone()
                side_stream = torch.cuda.Stream(device=device)
                side_stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(side_stream):
                    for w_idx in range(max(warmup_steps, 2)):
                        inp_cpu, lbl_cpu = batches[w_idx % len(batches)]
                        static_inp.copy_(inp_cpu)
                        static_lbl.copy_(lbl_cpu)
                        opt.zero_grad(set_to_none=True)
                        loss_fn(static_inp, static_lbl).backward()
                        opt.step()
                torch.cuda.current_stream(device).wait_stream(side_stream)
                torch.cuda.synchronize(device)

                cuda_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(cuda_graph):
                    opt.zero_grad(set_to_none=True)
                    g_loss = loss_fn(static_inp, static_lbl)
                    g_loss.backward()
                    opt.step()
                torch.cuda.synchronize(device)
                cuda_graph_active = True
            except torch.cuda.OutOfMemoryError:
                raise
            except (RuntimeError, TypeError, ValueError) as exc:
                cuda_graph = None
                static_inp = None
                static_lbl = None
                tracker.record(
                    "cuda_graph_fallback",
                    f"Static CUDA graph capture failed ({exc}); using eager timed loop",
                    expected=False,
                )

        if not cuda_graph_active:
            for w_idx in range(warmup_steps):
                inp_cpu, lbl_cpu = batches[w_idx % len(batches)]
                inp, lbl = inp_cpu.to(device), lbl_cpu.to(device)
                opt.zero_grad(set_to_none=True)
                loss_fn(inp, lbl).backward()
                opt.step()
                del inp, lbl

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        peak_bytes = 0
        step_ms_samples: list[float] = []
        tokens_per_step = batch_size * seq_len
        for r_idx in range(repeats):
            _flush_l2(device)
            inp_cpu, lbl_cpu = batches[r_idx % len(batches)]
            if cuda_graph_active and cuda_graph is not None and static_inp is not None and static_lbl is not None:
                static_inp.copy_(inp_cpu, non_blocking=True)
                static_lbl.copy_(lbl_cpu, non_blocking=True)
                torch.cuda.reset_peak_memory_stats(device)
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                stream = torch.cuda.current_stream(device)
                start_ev.record(stream)
                cuda_graph.replay()
                end_ev.record(stream)
                torch.cuda.synchronize(device)
                elapsed_ms = float(start_ev.elapsed_time(end_ev))
                peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
            elif device.type == "cuda":
                inp, lbl = inp_cpu.to(device), lbl_cpu.to(device)
                torch.cuda.reset_peak_memory_stats(device)
                start_ev = torch.cuda.Event(enable_timing=True)
                end_ev = torch.cuda.Event(enable_timing=True)
                stream = torch.cuda.current_stream(device)
                start_ev.record(stream)
                opt.zero_grad(set_to_none=True)
                loss_fn(inp, lbl).backward()
                opt.step()
                end_ev.record(stream)
                torch.cuda.synchronize(device)
                elapsed_ms = float(start_ev.elapsed_time(end_ev))
                peak_bytes = max(peak_bytes, torch.cuda.max_memory_allocated(device))
                del inp, lbl
            else:
                inp, lbl = inp_cpu.to(device), lbl_cpu.to(device)
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                loss_fn(inp, lbl).backward()
                opt.step()
                elapsed_ms = (time.perf_counter() - t0) * 1e3
                del inp, lbl
            if elapsed_ms <= 0:
                raise ValueError("Non-positive step time")
            step_ms_samples.append(elapsed_ms)

        tok_s_samples = [tokens_per_step / (ms / 1e3) for ms in step_ms_samples]
        tok_s_median = float(statistics.median(tok_s_samples))
        deciles = (
            statistics.quantiles(tok_s_samples, n=10, method="inclusive")
            if repeats > 1
            else tok_s_samples
        )
        tok_s_p10, tok_s_p90 = deciles[0], deciles[-1]
        step_ms_median = float(statistics.median(step_ms_samples))
        peak_hbm_gib = peak_bytes / (1024**3)

        if any(
            e["kind"] in ("fp8_mm_fallback", "fp8_scaled_mm_fallback", "fp8_shape_unaligned")
            for e in tracker.events
        ):
            precision_mode = "emulated"
        elif precision_mode == "native" and any(e["expected"] == "false" for e in tracker.events):
            precision_mode = "mixed"

        # Theoretical roofline pairing only when SKU is known and precision_mode is native.
        roofline_tok_s: float | None = None
        roofline_util_pct: float | None = None
        roofline_regime: str | None = None
        gpu_key = detect_gpu_key(gpu_name)
        if gpu_key is not None and precision_mode == "native":
            p_key = spec.weight_mode
            est = estimate_step(gpu=GPUS[gpu_key], model=model_spec, tokens=tokens_per_step, precision=p_key)
            roofline_tok_s = float(est["roofline_tok_s"])
            roofline_util_pct = round((tok_s_median / roofline_tok_s) * 100.0, 2) if roofline_tok_s > 0 else None
            roofline_regime = str(est["regime"])

        step1_loss = losses[0]
        loss_mean = sum(losses) / len(losses)

        step1_delta: float | None = None
        mean_delta: float | None = None
        grad_cos_mean: float | None = None
        grad_cos_min: float | None = None
        grad_l2: float | None = None
        within_budget: bool | None = None
        gradient_steps: list[dict[str, float | int]] = []

        if ref_state is not None or regime == "bf16_eager":
            step1_delta = relative_delta_pct(step1_loss, ref_state["step1_loss"]) if ref_state else 0.0
            mean_delta = relative_delta_pct(loss_mean, ref_state["loss_mean"]) if ref_state else 0.0
            for i, grads in enumerate(snapshots):
                reference = ref_state["snapshots"][i] if ref_state else grads
                metrics = compare_grad_snapshots(grads, reference)
                gradient_steps.append(metrics)
            grad_cos_mean = statistics.mean(g["grad_cosine_sim_mean"] for g in gradient_steps)
            grad_cos_min = min(g["grad_cosine_sim_min"] for g in gradient_steps)
            grad_l2 = max(g["grad_l2_rel_err"] for g in gradient_steps)
            within_budget = (
                abs(step1_delta) <= budget["step1_loss_max_rel_delta_pct"]
                and abs(mean_delta) <= budget["loss_mean_max_rel_delta_pct"]
                and grad_cos_min >= budget["grad_cosine_sim_min"]
                and grad_l2 <= budget["grad_l2_rel_err_max"]
            )

        record = RunRecord(
            schema_version=1,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),  # noqa: UP017 (Python 3.10)
            git_sha=_git_sha(),
            status="measured",
            model_id=model_id,
            regime=regime,
            precision_mode=precision_mode,
            gpu_name=gpu_name,
            compute_cap=compute_cap,
            device_type=device.type,
            seq_len=seq_len,
            batch_size=batch_size,
            lora_r=lora_r,
            warmup_steps=warmup_steps,
            measure_steps=measure_steps,
            repeats=repeats,
            batch_digest_sha256=batch_digest,
            tok_s_median=round(tok_s_median, 2),
            tok_s_p10=round(tok_s_p10, 2),
            tok_s_p90=round(tok_s_p90, 2),
            step_ms_median=round(step_ms_median, 3),
            peak_hbm_gib=round(peak_hbm_gib, 4),
            roofline_tok_s=roofline_tok_s,
            roofline_util_pct=roofline_util_pct,
            roofline_regime=roofline_regime,
            step1_loss=step1_loss,
            loss_mean=loss_mean,
            step1_loss_rel_delta_pct=step1_delta,
            loss_mean_rel_delta_pct=mean_delta,
            grad_cosine_sim_mean=grad_cos_mean,
            grad_cosine_sim_min=grad_cos_min,
            grad_l2_rel_err=grad_l2,
            within_budget=within_budget,
            fallback_events=tracker.events,
            notes={
                "seed": seed,
                "lora_alpha": lora_alpha,
                "lr": lr,
                "gradient_steps": gradient_steps,
                "step2_lora_B_nonzero": step2_b_nonzero,
                "optimizer": optimizer_name,
                "cuda_graph": cuda_graph_active,
                "fp8_scaling_mode": fp8_scaling_mode if spec.weight_mode in ("fp8", "fp4_adjoint") else None,
                "release_base_weight": release_base_weight,
            },
        )

        state = {
            "batch_digest": batch_digest,
            "step1_loss": step1_loss,
            "loss_mean": loss_mean,
            "snapshots": snapshots,
        }
        return record, state
    finally:
        model = None
        opt = None
        trainable = None
        loss_fn = None
        _loss_fn = None
        cuda_graph = None
        static_inp = None
        static_lbl = None
        if spec.use_compile and hasattr(torch, "_dynamo"):
            with contextlib.suppress(RuntimeError):
                torch._dynamo.reset()
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def run_sweep(
    *,
    model_id: str,
    regimes: list[str],
    seq_lens: list[int],
    batch_sizes: list[int],
    lora_r: int,
    lora_alpha: float,
    warmup_steps: int,
    measure_steps: int,
    repeats: int,
    seed: int,
    out_path: Path,
    resume: bool,
    device_str: str = "auto",
    contract_path: Path | None = None,
    lr: float = 1e-4,
    optimizer_name: str = "adamw",
    use_cuda_graph: bool = False,
    release_base_weight: bool = True,
) -> list[RunRecord]:
    if device_str == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_str)

    gpu_name, compute_cap = _device_info(device)
    budget = {
        "step1_loss_max_rel_delta_pct": 0.50,
        "loss_mean_max_rel_delta_pct": 0.50,
        "grad_cosine_sim_min": 0.990,
        "grad_l2_rel_err_max": 0.15,
    }
    if contract_path is not None:
        data = json.loads(contract_path.read_text(encoding="utf-8"))
        budget.update(data.get("precision_budget", {}))

    # Ensure bf16_eager runs first so every candidate has an exact reference anchor.
    ordered_regimes = ["bf16_eager"] + [r for r in regimes if r != "bf16_eager"]
    done = completed_keys(out_path) if resume else set()
    written: list[RunRecord] = []

    vocab_size = MODEL_PRESETS["tiny"].vocab if model_id == "tiny" else 32000
    if model_id != "tiny":
        from transformers import AutoConfig  # type: ignore

        vocab_size = int(AutoConfig.from_pretrained(model_id).vocab_size)

    for seq_len in seq_lens:
        for batch_size in batch_sizes:
            if resume and all((model_id, r, seq_len, batch_size, lora_r) in done for r in ordered_regimes):
                continue

            batches = _make_batches(
                num_steps=max(measure_steps, warmup_steps, repeats),
                batch_size=batch_size,
                seq_len=seq_len,
                vocab_size=vocab_size,
                seed=seed + seq_len * 31 + batch_size,
            )
            digest = batch_digest_sha256(batches[:measure_steps])
            ref_state: dict[str, Any] | None = None
            anchor_oomed = False

            for regime in ordered_regimes:
                key = (model_id, regime, seq_len, batch_size, lora_r)
                if resume and key in done and regime != "bf16_eager":
                    continue
                oom_text: str | None = None
                try:
                    record, state = run_single_regime(
                        model_id=model_id,
                        regime=regime,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        lora_r=lora_r,
                        lora_alpha=lora_alpha,
                        warmup_steps=warmup_steps,
                        measure_steps=measure_steps,
                        repeats=repeats,
                        seed=seed,
                        device=device,
                        batches=batches,
                        batch_digest=digest,
                        ref_state=None if regime == "bf16_eager" else ref_state,
                        budget=budget,
                        lr=lr,
                        optimizer_name=optimizer_name,
                        use_cuda_graph=use_cuda_graph,
                        release_base_weight=release_base_weight,
                        allow_unanchored=anchor_oomed,
                    )
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                except RuntimeError as exc:
                    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
                    if not is_oom:
                        raise
                    oom_text = str(exc)
                    if exc.__traceback__ is not None:
                        traceback.clear_frames(exc.__traceback__)

                if oom_text is not None:
                    if regime == "bf16_eager":
                        anchor_oomed = True
                    # Run GC outside the except block so Python's active exception frame is released.
                    gc.collect()
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    err_rec = RunRecord(
                        schema_version=1,
                        timestamp_utc=datetime.now(timezone.utc).isoformat(),  # noqa: UP017
                        git_sha=_git_sha(),
                        status="error",
                        model_id=model_id,
                        regime=regime,
                        precision_mode="unknown",
                        gpu_name=gpu_name,
                        compute_cap=compute_cap,
                        device_type=device.type,
                        seq_len=seq_len,
                        batch_size=batch_size,
                        lora_r=lora_r,
                        warmup_steps=warmup_steps,
                        measure_steps=measure_steps,
                        repeats=repeats,
                        batch_digest_sha256=digest,
                        tok_s_median=0.0,
                        tok_s_p10=0.0,
                        tok_s_p90=0.0,
                        step_ms_median=0.0,
                        peak_hbm_gib=0.0,
                        error_message=f"CUDA OOM: {oom_text}",
                        notes={"optimizer": optimizer_name, "cuda_graph": use_cuda_graph},
                    )
                    append_record(out_path, err_rec)
                    written.append(err_rec)
                    print(
                        f"[{regime:18s} | seq={seq_len:4d} b={batch_size} | ERROR   ] OOM ({oom_text})",
                        flush=True,
                    )
                    continue

                if regime == "bf16_eager":
                    ref_state = state
                    if resume and key in done:
                        continue
                append_record(out_path, record)
                written.append(record)
                dl_str = (
                    f"{record.loss_mean_rel_delta_pct:+.4f}%"
                    if record.loss_mean_rel_delta_pct is not None
                    else "n/a"
                )
                gc_str = (
                    f"{record.grad_cosine_sim_min:.5f}"
                    if record.grad_cosine_sim_min is not None
                    else "n/a"
                )
                print(
                    f"[{regime:18s} | seq={seq_len:4d} b={batch_size} | {record.precision_mode:8s}] "
                    f"{record.tok_s_median:9.1f} tok/s | HBM={record.peak_hbm_gib:5.2f} GiB | "
                    f"dLoss={dl_str} | gCosMin={gc_str} | budget={record.within_budget}",
                    flush=True,
                )
    return written


def main() -> None:
    p = argparse.ArgumentParser(description="Run precision-cliff LoRA SFT sweep")
    p.add_argument("--model", default="tiny", help="'tiny' (offline) or HF model id (e.g. Qwen/Qwen2.5-1.5B)")
    p.add_argument("--regimes", nargs="+", default=list(ALL_REGIMES), choices=ALL_REGIMES)
    p.add_argument("--seq-lens", type=int, nargs="+", default=[64])
    p.add_argument("--batch-sizes", type=int, nargs="+", default=[2])
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=float, default=16.0)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--optimizer", default="adamw", choices=("adamw", "muon"))
    p.add_argument("--cuda-graph", action="store_true", help="Enable static CUDA graph capture for batch=1 timed repeats")
    p.add_argument("--keep-base-weight", action="store_true", help="Keep BF16 shadow weights alongside FP8/FP4 caches")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--out", type=Path, default=Path("results/sweep.jsonl"))
    p.add_argument("--resume", action="store_true")
    p.add_argument("--contract", type=Path, default=Path("contract/phase0_contract.json"))
    args = p.parse_args()

    run_sweep(
        model_id=args.model,
        regimes=args.regimes,
        seq_lens=args.seq_lens,
        batch_sizes=args.batch_sizes,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        warmup_steps=args.warmup,
        measure_steps=args.steps,
        repeats=args.repeats,
        seed=args.seed,
        out_path=args.out,
        resume=args.resume,
        device_str=args.device,
        contract_path=args.contract,
        lr=args.lr,
        optimizer_name=args.optimizer,
        use_cuda_graph=args.cuda_graph,
        release_base_weight=not args.keep_base_weight,
    )


if __name__ == "__main__":
    main()
