#!/usr/bin/env bash
set -euo pipefail

GPU="H100"
MODEL="Qwen/Qwen2.5-1.5B"
PROFILE="smoke"
OPTIMIZER="adamw"
CUDA_GRAPH=0
SESSION=""
AUTH_MODE="oauth2"
RESUME_FILE=""
ALLOW_FALLBACK=0
SKIP_INSTALL=0
KEEP=0

usage() {
  cat <<'EOF'
Usage: ./scripts/run_colab.sh [OPTIONS]
  --gpu H100|A100|G4|L4       Colab GPU SKU (default: H100)
  --model <hf_model_id>       HuggingFace causal LM (default: Qwen/Qwen2.5-1.5B)
  --profile smoke|full        Sweep profile from phase0_contract.json (default: smoke)
  --optimizer adamw|muon      LoRA optimizer (default: adamw)
  --cuda-graph                Enable static CUDA graph capture for batch=1 timed repeats
  --resume <local.jsonl>      Resume into an existing local JSONL file
  --session <name>            Colab session name (default: pcb-<gpu>-<profile>)
  --auth oauth2|adc           Colab CLI auth mode (default: oauth2)
  --allow-fallback            Set PRECISION_CLIFF_STRICT_FALLBACK=0 (default: 1)
  --skip-install              Skip pip/uv package install on VM
  --keep                      Keep Colab VM alive after run (default: auto-stop)
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$(echo "$2" | tr '[:lower:]' '[:upper:]')"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --optimizer) OPTIMIZER="$2"; shift 2 ;;
    --cuda-graph) CUDA_GRAPH=1; shift ;;
    --resume) RESUME_FILE="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --auth) AUTH_MODE="$2"; shift 2 ;;
    --allow-fallback) ALLOW_FALLBACK=1; shift ;;
    --skip-install) SKIP_INSTALL=1; shift ;;
    --keep) KEEP=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown arg: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$GPU" in
  H100|A100|G4|L4) ;;
  *) echo "Unsupported --gpu '$GPU'. Allowed: H100, A100, G4, L4" >&2; exit 2 ;;
esac

case "$PROFILE" in
  smoke|full) ;;
  *) echo "Unsupported --profile '$PROFILE'. Allowed: smoke, full" >&2; exit 2 ;;
esac

case "$OPTIMIZER" in
  adamw|muon) ;;
  *) echo "Unsupported --optimizer '$OPTIMIZER'. Allowed: adamw, muon" >&2; exit 2 ;;
esac

if [[ -z "$SESSION" ]]; then
  GPU_LC="$(echo "$GPU" | tr '[:upper:]' '[:lower:]')"
  SESSION="pcb-${GPU_LC}-${PROFILE}"
fi

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
GIT_SHA="$(git -C "$ROOT" rev-parse --short HEAD 2>/dev/null || echo nogit)"
if [[ -n "$RESUME_FILE" ]]; then
  LOCAL_OUT="$RESUME_FILE"
else
  LOCAL_OUT="$ROOT/results/colab_${GPU}_${PROFILE}_${OPTIMIZER}_${STAMP}.jsonl"
fi
TARBALL="/tmp/precision-cliff-bench-${STAMP}.tar.gz"
COLAB=(colab --auth="$AUTH_MODE")
PROVISIONED=0
DOWNLOADED=0

echo "=== Verifying Colab account & Ultra compute units ==="
"${COLAB[@]}" whoami
"${COLAB[@]}" usage

cleanup() {
  rm -f "$TARBALL"
  if [[ "$PROVISIONED" -eq 1 && "$DOWNLOADED" -eq 0 ]]; then
    echo "=== Best-effort partial JSONL download -> $LOCAL_OUT ==="
    mkdir -p "$(dirname "$LOCAL_OUT")"
    "${COLAB[@]}" download -s "$SESSION" /content/pcb_out/sweep.jsonl "$LOCAL_OUT" >/dev/null 2>&1 || true
  fi
  if [[ "$PROVISIONED" -eq 1 && "$KEEP" -eq 0 ]]; then
    echo "=== Releasing Colab VM ($SESSION) ==="
    "${COLAB[@]}" stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

NEW_ARGS=(new -s "$SESSION" --gpu "$GPU")
if [[ "$GPU" == "A100" ]]; then
  NEW_ARGS+=(--high-mem)
fi

echo "=== Provisioning Colab GPU ($GPU) session=$SESSION ==="
"${COLAB[@]}" "${NEW_ARGS[@]}"
PROVISIONED=1

echo "=== Packing & uploading workspace (git_sha=$GIT_SHA) ==="
tar -czf "$TARBALL" -C "$ROOT" src scripts contract pyproject.toml
"${COLAB[@]}" upload -s "$SESSION" "$TARBALL" /content/pcb.tar.gz

if [[ -n "$RESUME_FILE" && -f "$RESUME_FILE" ]]; then
  echo "=== Uploading existing JSONL for --resume: $RESUME_FILE ==="
  "${COLAB[@]}" exec -s "$SESSION" --timeout 60 <<'PYEOF'
import os
os.makedirs("/content/pcb_out", exist_ok=True)
PYEOF
  "${COLAB[@]}" upload -s "$SESSION" "$RESUME_FILE" /content/pcb_out/sweep.jsonl
fi

STRICT_VAL=1
if [[ "$ALLOW_FALLBACK" -eq 1 ]]; then
  STRICT_VAL=0
fi

echo "=== Running sweep (profile=$PROFILE, optimizer=$OPTIMIZER, cuda_graph=$CUDA_GRAPH) on $GPU ==="
"${COLAB[@]}" exec -s "$SESSION" --timeout 0 \
  --env "PCB_GPU=$GPU" \
  --env "PCB_MODEL=$MODEL" \
  --env "PCB_PROFILE=$PROFILE" \
  --env "PCB_OPTIMIZER=$OPTIMIZER" \
  --env "PCB_CUDA_GRAPH=$CUDA_GRAPH" \
  --env "PCB_ALLOW_FALLBACK=$ALLOW_FALLBACK" \
  --env "PCB_SKIP_INSTALL=$SKIP_INSTALL" \
  --env "PRECISION_CLIFF_GIT_SHA=$GIT_SHA" \
  --env "PRECISION_CLIFF_STRICT_FALLBACK=$STRICT_VAL" <<'PYEOF'
import os, subprocess, sys

os.makedirs("/content/precision-cliff-bench", exist_ok=True)
os.makedirs("/content/pcb_out", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/pcb.tar.gz", "-C", "/content/precision-cliff-bench"], check=True)

cmd = [
    sys.executable,
    "/content/precision-cliff-bench/scripts/colab_bootstrap.py",
    "--repo-dir", "/content/precision-cliff-bench",
    "--gpu", os.environ["PCB_GPU"],
    "--model", os.environ["PCB_MODEL"],
    "--profile", os.environ["PCB_PROFILE"],
    "--optimizer", os.environ["PCB_OPTIMIZER"],
    "--out", "/content/pcb_out/sweep.jsonl",
]
if os.environ.get("PCB_CUDA_GRAPH") == "1":
    cmd.append("--cuda-graph")
if os.environ.get("PCB_ALLOW_FALLBACK") == "1":
    cmd.append("--allow-fallback")
if os.environ.get("PCB_SKIP_INSTALL") == "1":
    cmd.append("--skip-install")

proc = subprocess.Popen(
    cmd,
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    bufsize=1,
)
assert proc.stdout is not None
for line in proc.stdout:
    sys.stdout.write(line)
    sys.stdout.flush()
rc = proc.wait()
if rc != 0:
    raise SystemExit(rc)
PYEOF

echo "=== Downloading results -> $LOCAL_OUT ==="
mkdir -p "$(dirname "$LOCAL_OUT")"
"${COLAB[@]}" download -s "$SESSION" /content/pcb_out/sweep.jsonl "$LOCAL_OUT"
DOWNLOADED=1
PYTHONPATH="$ROOT/src" python3 -m precision_cliff.report "$LOCAL_OUT"
