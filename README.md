# GPU Itemset Mining

CUDA-accelerated Apriori frequent-itemset mining.  Transactions are encoded as
`uint64` bitsets; support counting becomes a bitwise `AND` + warp-shuffle
reduction on the GPU.

**Benchmarks on [Kosarak](http://fimi.uantwerpen.be/data/) at 0.4 % support (990 k transactions, RTX 4090)**

| Method | Total time | GPU kernel only |
|--------|-----------|----------------|
| Single-machine Apriori (CPU) | 16.09 s | — |
| Spark FP-Growth | 1.84 s | — |
| **GPU Apriori (this repo)** | **7.17 s** | **0.266 s** |

The kernel itself runs in **0.012–0.266 s** depending on support threshold.
The dominant cost (~6.4 s) is Python bitset construction + H→D transfer of 32 MB;
the CUDA support-counting kernel is 60–1000× faster than the CPU baseline on that step alone.

| Support | Frequent itemsets | Kernel time | Total time |
|---------|------------------|-------------|------------|
| 0.4 % | 886 | 0.266 s | 7.17 s |
| 0.5 % | 621 | 0.100 s | 6.61 s |
| 0.6 % | 468 | 0.029 s | 6.19 s |
| 0.8 % | 280 | 0.012 s | 5.87 s |

---

## How it works

After finding frequent 1-itemsets, items are remapped to `0..F-1`.  Each
transaction becomes `W = ⌈F/64⌉` words.  Testing whether candidate `C` is a
subset of transaction `T` reduces to:

```
(T[0] & C[0]) == C[0]  &&  (T[1] & C[1]) == C[1]  &&  ...
```

The CUDA kernel assigns one block per candidate; threads stride over all `N`
transactions and accumulate a local count, then reduce with warp shuffles.
Transactions are uploaded once (`SupportCounter`) and reused across every
Apriori level.

```
src/
  support_counter.cuh   # kernel declaration + SupportCounter RAII class
  support_counter.cu    # kernel, warp-shuffle reduction, NVTX markers
  bindings.cpp          # pybind11: count_support() + SupportCounter
python/
  gpu_apriori.py        # Apriori loop: CPU candidate gen + GPU counting
  benchmark.py          # sweep across support levels and dataset sizes
slurm/
  sweep.slurm           # array job: 4 supports × 3 sizes (12 tasks)
  aggregate_results.py  # collect per-task JSON → summary CSV
k8s/
  benchmark-job.yaml    # Job template
  generate_jobs.py      # render + optionally apply one Job per config
profiling/
  run_nsight.sh         # nsys profile → .nsys-rep + text/CSV kernel table
```

---

## Build

**Requirements:** CUDA ≥ 11.8, CMake ≥ 3.18, Python ≥ 3.8, pybind11

```bash
pip install "pybind11[global]" numpy pandas

cmake -B build -DCMAKE_CUDA_ARCHITECTURES="80"   # 70=V100 75=T4 80=A100 90=H100
cmake --build build -j$(nproc)
cmake --install build          # copies gpu_mining_ext.so into python/
```

Or via pip:

```bash
CUDA_ARCH="80" pip install -e .
```

---

## Run

```bash
# single benchmark
python python/benchmark.py --data data/kosarak.dat --support 0.004

# sweep four support thresholds
python python/benchmark.py \
    --data data/kosarak.dat \
    --support-sweep 0.004 0.005 0.006 0.008 \
    --output results/sweep.json
```

Use from Python directly:

```python
from python.gpu_apriori import load_transactions, mine_gpu

txns = load_transactions("data/kosarak.dat")
freq_itemsets, timings = mine_gpu(txns, min_support=0.004)
print(f"{len(freq_itemsets)} frequent itemsets in {timings['total']:.3f}s")
```

---

## Docker

```bash
docker build -t gpu-itemset-mining .
docker run --gpus all gpu-itemset-mining --support 0.004
```

---

## Cluster sweep

**Slurm** (12 tasks: 4 supports × 3 dataset sizes):

```bash
sbatch slurm/sweep.slurm
python3 slurm/aggregate_results.py results/
```

**Kubernetes:**

```bash
python3 k8s/generate_jobs.py --apply
kubectl get jobs -l app=gpu-itemset-sweep -w
```

---

## Profiling with Nsight Systems

```bash
bash profiling/run_nsight.sh 0.004 990002
nsys-ui profiling/reports/apriori_s0.004_*.nsys-rep
```

NVTX ranges in the timeline:

| Range | What to look for |
|---|---|
| `DeviceSupportCounter::ctor` | One-time H→D upload (amortised across all levels) |
| `support_counting_kernel` | Per-level kernel time vs. candidate count |
| `count_support_kernel` (CUDA row) | SM occupancy, warp efficiency |

---

## Requirements

```
numpy
pandas
pybind11>=2.11
mlxtend          # optional, for CPU baseline comparison
pyyaml           # optional, for k8s/generate_jobs.py
```
