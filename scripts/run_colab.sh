#!/usr/bin/env bash
set -euo pipefail

GPU="H100"
MODEL="Qwen/Qwen2.5-1.5B"
PROFILE="smoke"
SESSION="pcb-gpu"
AUTH_MODE="oauth2"
KEEP=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpu) GPU="$2"; shift 2 ;;
    --model) MODEL="$2"; shift 2 ;;
    --profile) PROFILE="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --auth) AUTH_MODE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
LOCAL_OUT="$ROOT/results/colab_${GPU}_${PROFILE}_${STAMP}.jsonl"
TARBALL="/tmp/precision-cliff-bench-${STAMP}.tar.gz"
COLAB=(colab --auth="$AUTH_MODE")

echo "=== Verifying Colab account & Ultra compute units ==="
"${COLAB[@]}" whoami
"${COLAB[@]}" usage

cleanup() {
  rm -f "$TARBALL"
  if [[ "$KEEP" -eq 0 ]]; then
    echo "=== Releasing Colab VM ($SESSION) ==="
    "${COLAB[@]}" stop -s "$SESSION" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

echo "=== Provisioning Colab GPU ($GPU) session=$SESSION ==="
"${COLAB[@]}" new -s "$SESSION" --gpu "$GPU" --high-mem

echo "=== Packing & uploading workspace ==="
tar -czf "$TARBALL" -C "$ROOT" src scripts contract pyproject.toml
"${COLAB[@]}" upload -s "$SESSION" "$TARBALL" /content/pcb.tar.gz

echo "=== Running sweep ($PROFILE) on $GPU ==="
"${COLAB[@]}" exec -s "$SESSION" <<PYEOF
import os, subprocess, sys
os.makedirs("/content/precision-cliff-bench", exist_ok=True)
subprocess.run(["tar", "-xzf", "/content/pcb.tar.gz", "-C", "/content/precision-cliff-bench"], check=True)
cmd = [
    sys.executable,
    "/content/precision-cliff-bench/scripts/colab_bootstrap.py",
    "--repo-dir", "/content/precision-cliff-bench",
    "--model", "$MODEL",
    "--profile", "$PROFILE",
    "--out", "/content/pcb_out/sweep.jsonl",
]
subprocess.run(cmd, check=True)
PYEOF

echo "=== Downloading results -> $LOCAL_OUT ==="
mkdir -p "$ROOT/results"
"${COLAB[@]}" download -s "$SESSION" /content/pcb_out/sweep.jsonl "$LOCAL_OUT"
PYTHONPATH="$ROOT/src" python3 -m precision_cliff.report "$LOCAL_OUT"
