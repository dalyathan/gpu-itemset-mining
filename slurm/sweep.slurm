#!/bin/bash
# Slurm array job: benchmark GPU Apriori across 4 support levels × 3 dataset sizes.
#
# Submit:
#   sbatch slurm/sweep.slurm
#
# Collect results after all tasks finish:
#   python3 slurm/aggregate_results.py results/

#SBATCH --job-name=gpu-itemset-sweep
#SBATCH --array=0-11%4           # 12 tasks, run at most 4 concurrently
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=00:45:00
#SBATCH --output=logs/sweep_%A_%a.out
#SBATCH --error=logs/sweep_%A_%a.err
#SBATCH --mail-type=FAIL

# ─── Parameter grid ──────────────────────────────────────────────────────────
SUPPORTS=(0.004 0.005 0.006 0.008)
SIZES=(250000 500000 990002)

SUP_IDX=$(( SLURM_ARRAY_TASK_ID / ${#SIZES[@]} ))
SZ_IDX=$(( SLURM_ARRAY_TASK_ID % ${#SIZES[@]} ))

SUP=${SUPPORTS[$SUP_IDX]}
SIZE=${SIZES[$SZ_IDX]}

# ─── Environment ─────────────────────────────────────────────────────────────
module load cuda/12.3 python/3.11

PROJECT_DIR="$SLURM_SUBMIT_DIR"
cd "$PROJECT_DIR"

# Build extension if not already built
if [ ! -f "build/gpu_mining_ext.so" ] && [ ! -f "python/gpu_mining_ext.so" ]; then
    echo "Building extension..."
    cmake -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j"$SLURM_CPUS_ON_NODE"
    cmake --install build
fi
export PYTHONPATH="$PROJECT_DIR/python:$PYTHONPATH"

# ─── Run ─────────────────────────────────────────────────────────────────────
echo "=============================="
echo "SLURM_ARRAY_TASK_ID : $SLURM_ARRAY_TASK_ID"
echo "support             : $SUP"
echo "max_transactions    : $SIZE"
echo "node                : $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "=============================="

mkdir -p results

python3 python/benchmark.py \
    --data     data/kosarak.dat \
    --support  "$SUP" \
    --max-transactions "$SIZE" \
    --repeat   3 \
    --output   "results/sweep_${SLURM_ARRAY_JOB_ID}_task${SLURM_ARRAY_TASK_ID}_s${SUP}_n${SIZE}.json"

echo "Task $SLURM_ARRAY_TASK_ID done."
