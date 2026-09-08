#!/usr/bin/env python3
"""
Benchmark GPU Apriori against the two CPU baselines.

Baselines (Kosarak, 0.4 % support, full dataset):
  Single-machine Apriori : 16.09 s
  Spark Apriori          :  1.84 s

Usage
-----
  python benchmark.py --data data/kosarak.dat --support 0.004
  python benchmark.py --data data/kosarak.dat --support 0.004 --cpu-baseline
  python benchmark.py --support-sweep 0.004 0.005 0.006 0.008
"""
from __future__ import annotations
import argparse, json, os, sys, time
import numpy as np

# Allow running from project root without installing.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from gpu_apriori import load_transactions, mine_gpu

# ─── CPU baselines ───────────────────────────────────────────────────────────

def run_mlxtend_apriori(transactions, min_support: float):
    """mlxtend single-machine Apriori (reference baseline)."""
    try:
        from mlxtend.frequent_patterns import apriori
        from mlxtend.preprocessing import TransactionEncoder
        import pandas as pd
    except ImportError:
        return None, None

    te = TransactionEncoder()
    encoded = te.fit_transform([[str(x) for x in t] for t in transactions])
    df = pd.DataFrame(encoded, columns=te.columns_)

    t0 = time.perf_counter()
    freq = apriori(df, min_support=min_support, use_colnames=True)
    return len(freq), time.perf_counter() - t0


def run_spark_apriori(dataset_path: str, min_support: float, max_transactions: int | None):
    """Invoke Spark FP-Growth via spark-submit (best-effort)."""
    import subprocess, shutil
    if not shutil.which("spark-submit"):
        return None, None

    script = os.path.join(os.path.dirname(__file__), "spark_baseline.py")
    if not os.path.exists(script):
        return None, None

    args = [
        "spark-submit", script,
        "--data", dataset_path,
        "--support", str(min_support),
    ]
    if max_transactions:
        args += ["--max-transactions", str(max_transactions)]

    t0 = time.perf_counter()
    ret = subprocess.run(args, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0

    if ret.returncode != 0:
        return None, None
    try:
        data = json.loads(ret.stdout.strip().split("\n")[-1])
        return data.get("count"), elapsed
    except Exception:
        return None, elapsed


# ─── Main ─────────────────────────────────────────────────────────────────────

def benchmark_one(
    dataset_path: str,
    min_support: float,
    max_transactions: int | None,
    repeat: int,
    run_cpu: bool,
) -> dict:
    print(f"\n{'='*60}")
    print(f"Dataset          : {dataset_path}")
    print(f"min_support      : {min_support}")
    print(f"max_transactions : {max_transactions or 'all'}")
    print(f"{'='*60}")

    transactions = load_transactions(dataset_path, max_transactions)
    N = len(transactions)
    print(f"Loaded {N:,} transactions")

    record = {
        "dataset": dataset_path,
        "num_transactions": N,
        "min_support": min_support,
        "gpu_runs": [],
    }

    # ── GPU ──────────────────────────────────────────────────────────────────
    for r in range(repeat):
        print(f"\n--- GPU run {r+1}/{repeat} ---")
        freq, timings = mine_gpu(transactions, min_support, verbose=(r == 0))
        record["gpu_runs"].append({
            "run": r,
            "num_frequent_itemsets": len(freq),
            "timings": timings,
        })
        print(f"  GPU total  : {timings['total']:.3f} s")
        print(f"  GPU kernel : {timings.get('gpu_kernel', 0):.3f} s")
        print(f"  Upload     : {timings.get('upload_transactions', 0):.3f} s")
        print(f"  Cand gen   : {timings.get('candidate_gen', 0):.3f} s")

    gpu_totals = [r["timings"]["total"] for r in record["gpu_runs"]]
    record["gpu_summary"] = {
        "mean": float(np.mean(gpu_totals)),
        "std":  float(np.std(gpu_totals)),
        "min":  float(np.min(gpu_totals)),
    }
    print(f"\nGPU  mean={record['gpu_summary']['mean']:.3f}s"
          f"  std={record['gpu_summary']['std']:.3f}s"
          f"  min={record['gpu_summary']['min']:.3f}s")

    # ── CPU baselines ─────────────────────────────────────────────────────────
    if run_cpu:
        print("\n--- CPU baseline (mlxtend) ---")
        cnt, cpu_t = run_mlxtend_apriori(transactions, min_support)
        if cpu_t is not None:
            record["cpu_baseline"] = {"count": cnt, "time": cpu_t}
            print(f"  CPU Apriori: {cnt} itemsets in {cpu_t:.3f} s")
            speedup = cpu_t / record["gpu_summary"]["min"]
            print(f"  GPU speedup over CPU: {speedup:.1f}×")
        else:
            print("  mlxtend not available — skipping CPU baseline")

    # Hardcoded published baselines for quick comparison
    BASELINES = {
        "single_machine_apriori_s": 16.09,
        "spark_apriori_s":           1.84,
    }
    record["published_baselines"] = BASELINES
    gpu_min = record["gpu_summary"]["min"]
    for name, t in BASELINES.items():
        label = name.replace("_s", "").replace("_", " ")
        print(f"  Speedup vs {label}: {t / gpu_min:.1f}×")

    return record


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/kosarak.dat")
    parser.add_argument("--support", type=float, default=0.004)
    parser.add_argument("--support-sweep", type=float, nargs="+",
                        help="Run multiple support thresholds")
    parser.add_argument("--max-transactions", type=int, default=None)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--cpu-baseline", action="store_true")
    parser.add_argument("--output", default=None,
                        help="Write results JSON to this path")
    args = parser.parse_args()

    support_levels = args.support_sweep if args.support_sweep else [args.support]
    all_records = []

    for sup in support_levels:
        rec = benchmark_one(
            args.data, sup, args.max_transactions, args.repeat, args.cpu_baseline
        )
        all_records.append(rec)

    if args.output:
        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        with open(args.output, "w") as fh:
            json.dump(all_records if len(all_records) > 1 else all_records[0],
                      fh, indent=2)
        print(f"\nResults → {args.output}")


if __name__ == "__main__":
    main()
