#!/usr/bin/env bash
# 05_run_arm_bench.sh — Run ARM Cortex-A53 CPU baseline (1-thread & 4-thread, FP32 & Q16).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/05_arm_bench.log"

PY=python3
if ! python3 -c "import numpy" 2>/dev/null && [ -x /usr/local/share/pynq-venv/bin/python3 ]; then
  PY=/usr/local/share/pynq-venv/bin/python3
fi

exec > >(tee "$LOG") 2>&1
echo "=== [05_run_arm_bench] $(date '+%Y-%m-%d %H:%M:%S %z') | PY=$PY ==="

echo "--- ARM A53 FP32 (1 thread) ---"
"$PY" "$ROOT/busi/deploy/bench_arm_a53.py" --threads 1 --iters 20 --dtype fp32 --json-out "$ROOT/logs/arm_a53_fp32_t1.json" "$@"

echo "--- ARM A53 FP32 (4 threads) ---"
"$PY" "$ROOT/busi/deploy/bench_arm_a53.py" --threads 4 --iters 20 --dtype fp32 --json-out "$ROOT/logs/arm_a53_fp32_t4.json" "$@"

echo "--- ARM A53 Q16.16xQ1.8 integer (1 thread) ---"
"$PY" "$ROOT/busi/deploy/bench_arm_a53.py" --threads 1 --iters 10 --dtype q16 --json-out "$ROOT/logs/arm_a53_q16_t1.json" "$@"

echo "--- ARM A53 Q16.16xQ1.8 integer (4 threads) ---"
"$PY" "$ROOT/busi/deploy/bench_arm_a53.py" --threads 4 --iters 10 --dtype q16 --json-out "$ROOT/logs/arm_a53_q16_t4.json" "$@"

echo "=== [05_run_arm_bench] DONE (log: $LOG) ==="
