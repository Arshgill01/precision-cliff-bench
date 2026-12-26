#!/usr/bin/env python3
"""Build a self-contained Google Colab Web UI notebook (.ipynb) for precision-cliff-bench.

Useful whenever `google-colab-cli`'s headless `/tun/m/assign` tunnel endpoint hits 503 timeouts
while the Colab Web UI allocates GPUs (H100 / G4 / A100 / L4 / T4) normally.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
from pathlib import Path
import subprocess
import tarfile

INCLUDE_PATHS = (
    "src",
    "scripts/colab_bootstrap.py",
    "contract",
    "pyproject.toml",
)


def _git_sha(root: Path) -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
            )
            .decode()
            .strip()
        )
    except Exception:
        return "nogit"


def _pack_workspace_b64(root: Path) -> str:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for rel in INCLUDE_PATHS:
            full = root / rel
            if not full.exists():
                continue
            if full.is_file():
                tf.add(full, arcname=rel)
            else:
                for p in sorted(full.rglob("*")):
                    if "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                        continue
                    if p.is_file():
                        tf.add(p, arcname=str(p.relative_to(root)))
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _code_cell(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in src.splitlines()],
    }


def _md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in src.splitlines()],
    }


def build_notebook(root: Path, out_path: Path) -> Path:
    sha = _git_sha(root)
    payload = _pack_workspace_b64(root)

    md_intro = f"""# precision-cliff-bench — Colab Web GPU Runner (`git_sha={sha}`)

1. **Runtime -> Change runtime type** -> pick the best available GPU (`H100` > `G4` > `A100` > `L4` > `T4`).
2. Adjust `PROFILE` (`"smoke"` or `"full"`) in Cell 2 if desired.
3. **Runtime -> Run all** — the final cell renders the Markdown table and downloads the crash-safe `.jsonl` directly to your machine (drop it into `results/`)."""

    cell_unpack = f"""# Cell 1: Inspect GPU & unpack precision-cliff-bench workspace (git_sha={sha})
import base64, io, os, subprocess, tarfile, torch

GIT_SHA = "{sha}"
os.environ["PRECISION_CLIFF_GIT_SHA"] = GIT_SHA
os.environ["PRECISION_CLIFF_STRICT_FALLBACK"] = "1"

assert torch.cuda.is_available(), "No GPU attached! Switch Runtime -> Change runtime type -> GPU."
gpu_name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {{gpu_name}} | sm_{{cap[0]}}{{cap[1]}} | {{vram_gib:.1f}} GiB | torch {{torch.__version__}} | git_sha={{GIT_SHA}}")

PAYLOAD_B64 = (
    "{payload}"
)
REPO_DIR = "/content/precision-cliff-bench"
os.makedirs(REPO_DIR, exist_ok=True)
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD_B64)), mode="r:gz") as tf:
    tf.extractall(REPO_DIR)
print("Unpacked workspace to", REPO_DIR)
"""

    cell_run = """# Cell 2: Run precision-cliff-bench sweep (resumable, per-cell JSONL flush, persistent /content/pcb_cache)
import datetime, os, re, subprocess, sys, torch

PROFILE = "smoke"             # "smoke" (seq 1024, 4096; b=1) or "full" (seq 1024, 4096, 8192; b=1, 4)
MODEL = "Qwen/Qwen2.5-1.5B"
OPTIMIZER = "adamw"           # "adamw" or "muon"
CUDA_GRAPH = False            # True to enable static CUDA graph capture on batch=1 timed repeats

gpu_tag = re.sub(r"[^A-Za-z0-9]+", "_", torch.cuda.get_device_name(0)).strip("_")
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
OUT_PATH = f"/content/pcb_out/colab_{gpu_tag}_{PROFILE}_{OPTIMIZER}_{stamp}.jsonl"
os.makedirs("/content/pcb_out", exist_ok=True)

cmd = [
    sys.executable,
    "/content/precision-cliff-bench/scripts/colab_bootstrap.py",
    "--repo-dir", "/content/precision-cliff-bench",
    "--gpu", "auto",
    "--model", MODEL,
    "--profile", PROFILE,
    "--optimizer", OPTIMIZER,
    "--out", OUT_PATH,
]
if CUDA_GRAPH:
    cmd.append("--cuda-graph")

print("Running:", " ".join(cmd), flush=True)
proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise RuntimeError(f"colab_bootstrap.py exited with code {rc}")
print("Saved JSONL:", OUT_PATH)
"""

    cell_report = """# Cell 3: Print precision-cliff report & download JSONL to local machine
import sys
from pathlib import Path

sys.path.insert(0, "/content/precision-cliff-bench/src")
from precision_cliff.report import render_markdown
from precision_cliff.schema import load_records

records = load_records(Path(OUT_PATH))
print(render_markdown(records))

try:
    from google.colab import files  # type: ignore

    files.download(OUT_PATH)
except Exception as exc:
    print(f"Auto-download skipped ({exc}); manually download {OUT_PATH} from the Colab Files sidebar.")
"""

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": [
            _md_cell(md_intro),
            _code_cell(cell_unpack),
            _code_cell(cell_run),
            _code_cell(cell_report),
        ],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2) + "\n", encoding="utf-8")
    return out_path


def main() -> None:
    p = argparse.ArgumentParser(description="Build self-contained Colab Web UI notebook")
    p.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "colab_web_runner.ipynb",
    )
    args = p.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = build_notebook(root, args.out)
    print(f"Built {out} ({out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
