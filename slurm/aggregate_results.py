#!/usr/bin/env python3
"""Aggregate per-task JSON results from the Slurm sweep into a summary CSV."""
import json, os, sys, glob
import pandas as pd

results_dir = sys.argv[1] if len(sys.argv) > 1 else "results"
records = []
for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
    with open(path) as fh:
        data = json.load(fh)
    # Normalize list vs single record
    items = data if isinstance(data, list) else [data]
    for d in items:
        gpu_runs = d.get("gpu_runs", [])
        if not gpu_runs:
            continue
        gpu_times = [r["timings"]["total"] for r in gpu_runs]
        records.append({
            "support":    d["min_support"],
            "N":          d["num_transactions"],
            "gpu_mean_s": round(sum(gpu_times) / len(gpu_times), 4),
            "gpu_min_s":  round(min(gpu_times), 4),
            "gpu_kernel_s": round(
                sum(r["timings"].get("gpu_kernel", 0) for r in gpu_runs) / len(gpu_runs), 4
            ),
            "num_freq": gpu_runs[-1]["num_frequent_itemsets"],
        })

df = pd.DataFrame(records).sort_values(["N", "support"])
out = os.path.join(results_dir, "summary.csv")
df.to_csv(out, index=False)
print(df.to_string(index=False))
print(f"\nSaved → {out}")
