from precision_cliff.roofline import GPUS, MODEL_PRESETS, detect_gpu_key, estimate_step


def test_detect_gpu_key():
    assert detect_gpu_key("NVIDIA H100 80GB HBM3") == "H100"
    assert detect_gpu_key("NVIDIA A100-SXM4-40GB") == "A100-40"
    assert detect_gpu_key("NVIDIA A100-SXM4-80GB") == "A100"
    assert detect_gpu_key("NVIDIA L4") == "L4"
    assert detect_gpu_key("NVIDIA RTX PRO 6000 Blackwell") == "G4"


def test_fp8_beats_bf16_on_native_gpus():
    for sku in ("L4", "H100", "G4", "B200"):
        bf16 = estimate_step(gpu=GPUS[sku], model=MODEL_PRESETS["qwen2.5-1.5b"], tokens=4096, precision="bf16")
        fp8 = estimate_step(gpu=GPUS[sku], model=MODEL_PRESETS["qwen2.5-1.5b"], tokens=4096, precision="fp8")
        assert fp8["native_tensor_cores"] is True
        assert fp8["roofline_tok_s"] > bf16["roofline_tok_s"]
        assert fp8["weight_gib"] < bf16["weight_gib"]


def test_a100_marks_fp8_as_non_native():
    fp8 = estimate_step(gpu=GPUS["A100"], model=MODEL_PRESETS["qwen2.5-1.5b"], tokens=4096, precision="fp8")
    assert fp8["native_tensor_cores"] is False
