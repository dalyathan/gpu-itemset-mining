#!/usr/bin/env bash
# Profile GPU Apriori with NVIDIA Nsight Systems.
#
# Prerequisites:
#   - nsys on PATH  (Nsight Systems CLI, ships with CUDA Toolkit ≥ 11.8)
#   - gpu_mining_ext.so built (run cmake first)
#
# Usage:
#   bash profiling/run_nsight.sh [support] [max_transactions]
#   bash profiling/run_nsight.sh 0.004 990002
#
# Output files (in profiling/reports/):
#   *.nsys-rep    — open in Nsight Systems UI: nsys-ui <file>
#   *_summary.txt — GPU kernel duration table (text)
#   *_cuda.csv    — per-kernel CSV for plotting

set -euo pipefail

SUPPORT="${1:-0.004}"
MAX_TRANS="${2:-990002}"
DATA="${3:-data/kosarak.dat}"

# ── Locate project root ──────────────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${PROJECT_DIR}"

export PYTHONPATH="${PROJECT_DIR}/python:${PYTHONPATH:-}"

# ── Output paths ─────────────────────────────────────────────────────────────
REPORTS_DIR="${PROJECT_DIR}/profiling/reports"
mkdir -p "${REPORTS_DIR}"
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BASENAME="${REPORTS_DIR}/apriori_s${SUPPORT}_n${MAX_TRANS}_${TIMESTAMP}"

echo "========================================================"
echo "  Nsight Systems profile"
echo "  support          : ${SUPPORT}"
echo "  max_transactions : ${MAX_TRANS}"
echo "  output           : ${BASENAME}.nsys-rep"
echo "========================================================"

# ── Profile ──────────────────────────────────────────────────────────────────
# --trace=cuda,nvtx  — capture CUDA kernels + NVTX range markers
# --sample=cpu       — CPU call-stack sampling (shows Python overhead)
# --cudabacktrace=all — full GPU backtraces for allocation events
# --stats=true       — print kernel stats to stdout at the end
nsys profile \
    --trace=cuda,nvtx,osrt \
    --sample=cpu \
    --cudabacktrace=all \
    --stats=true \
    --force-overwrite=true \
    --output="${BASENAME}" \
    python3 python/benchmark.py \
        --data "${DATA}" \
        --support "${SUPPORT}" \
        --max-transactions "${MAX_TRANS}" \
        --repeat 1

echo ""
echo "Profile saved: ${BASENAME}.nsys-rep"

# ── Text summary (kernel duration table) ─────────────────────────────────────
if nsys stats --help &>/dev/null; then
    echo ""
    echo "── GPU kernel summary ──────────────────────────────────────────"
    nsys stats \
        --report gputrace \
        --format table \
        "${BASENAME}.nsys-rep" \
        | tee "${BASENAME}_summary.txt"

    # CSV for further analysis / plotting
    nsys stats \
        --report gputrace \
        --format csv \
        --output "${BASENAME}_cuda" \
        "${BASENAME}.nsys-rep" 2>/dev/null || true

    echo ""
    echo "Summary → ${BASENAME}_summary.txt"
fi

echo ""
echo "Open in Nsight Systems UI:"
echo "  nsys-ui ${BASENAME}.nsys-rep"
echo ""
echo "Key things to look for:"
echo "  1. NVTX range 'support_counting_kernel' — time per Apriori level"
echo "  2. NVTX range 'DeviceSupportCounter::ctor' — one-time upload cost"
echo "  3. GPU SM occupancy (Timeline → CUDA HW rows)"
echo "  4. Memory transfers (cudaMemcpy H→D vs kernel time)"
