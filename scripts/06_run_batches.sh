#!/usr/bin/env bash
# 06_run_batches.sh — Verify 0 LSB on full 122 BUSI Test + 256 BrEaST External images (378 total) on v2.
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
  echo "[ERROR] Please run with sudo: sudo bash $0 $*" >&2
  exit 1
fi
command -v xmutil >/dev/null 2>&1 && (xmutil unloadapp 2>/dev/null || true)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/06_batches_378.log"

PY=python3
BACKEND=sysfs
if [ -x /usr/local/share/pynq-venv/bin/python3 ] && /usr/local/share/pynq-venv/bin/python3 -c "import pynq" 2>/dev/null; then
  PY=/usr/local/share/pynq-venv/bin/python3
  BACKEND=pynq
elif python3 -c "import pynq" 2>/dev/null; then
  BACKEND=pynq
fi

exec > >(tee "$LOG") 2>&1
echo "=== [06_run_batches] $(date '+%Y-%m-%d %H:%M:%S %z') | PY=$PY BACKEND=$BACKEND ==="

echo "--- Batch 1/2: BUSI Test (122 images, v2 QAT Gate 2b) ---"
"$PY" "$ROOT/busi/deploy/run_kv260.py" --arch v2 --backend "$BACKEND" \
  --batch-npz "$ROOT/busi/batches/kv260_batch_busi_test122.npz" \
  --out-npz "$ROOT/logs/hw_out_busi122.npz" "$@"

echo "--- Batch 2/2: BrEaST External Validation (256 images, v2 QAT Gate 2b, --no-load-bit) ---"
"$PY" "$ROOT/busi/deploy/run_kv260.py" --arch v2 --backend "$BACKEND" --no-load-bit \
  --batch-npz "$ROOT/busi/batches/kv260_batch_breast256.npz" \
  --out-npz "$ROOT/logs/hw_out_breast256.npz" "$@"

echo "=== [06_run_batches] DONE (log: $LOG) ==="
