#!/usr/bin/env bash
# run_all.sh — Full silicon verification & benchmark suite on KR260/KV260.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

bash "$SCRIPT_DIR/01_check_board.sh"
bash "$SCRIPT_DIR/02_run_v2.sh"
bash "$SCRIPT_DIR/03_run_v1.sh"
bash "$SCRIPT_DIR/04_run_v1_qat.sh"
bash "$SCRIPT_DIR/05_run_arm_bench.sh"
if [ -f "$ROOT/busi/batches/kv260_batch_busi_test122.npz" ]; then
  bash "$SCRIPT_DIR/06_run_batches.sh"
fi

echo ""
echo "========================================================"
echo "ALL BOARD EXPERIMENTS COMPLETE! Logs saved in: $ROOT/logs"
ls -lh "$ROOT/logs"
echo "========================================================"
