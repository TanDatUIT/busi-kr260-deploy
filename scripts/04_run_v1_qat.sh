#!/usr/bin/env bash
# 04_run_v1_qat.sh — Run busi_ae_soc v1-qat (Stage C: v1 bitstream + QAT Gate 2b weights) 5/5 0 LSB + --bench 20.
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
  echo "[ERROR] Please run with sudo: sudo bash $0 $*" >&2
  exit 1
fi
command -v xmutil >/dev/null 2>&1 && (xmutil unloadapp 2>/dev/null || true)

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/04_v1_qat.log"

PY=python3
BACKEND=sysfs
if [ -x /usr/local/share/pynq-venv/bin/python3 ] && /usr/local/share/pynq-venv/bin/python3 -c "import pynq" 2>/dev/null; then
  PY=/usr/local/share/pynq-venv/bin/python3
  BACKEND=pynq
elif python3 -c "import pynq" 2>/dev/null; then
  BACKEND=pynq
fi

exec > >(tee "$LOG") 2>&1
echo "=== [04_run_v1_qat] $(date '+%Y-%m-%d %H:%M:%S %z') | PY=$PY BACKEND=$BACKEND ==="
"$PY" "$ROOT/busi/deploy/run_kv260.py" --arch v1-qat --backend "$BACKEND" --all --bench 20 "$@"
echo "=== [04_run_v1_qat] DONE (log: $LOG) ==="
