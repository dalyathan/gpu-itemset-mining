#!/usr/bin/env python3
"""
Generate one Kubernetes Job manifest per (support, dataset-size) combination,
then optionally apply them all.

Usage
-----
  python3 k8s/generate_jobs.py                 # write YAML to k8s/jobs/
  python3 k8s/generate_jobs.py --apply         # write + kubectl apply
  python3 k8s/generate_jobs.py --dry-run       # print YAML only
"""
import argparse, os, subprocess, sys
from pathlib import Path

SUPPORTS = [0.004, 0.005, 0.006, 0.008]
SIZES    = [250_000, 500_000, 990_002]

TEMPLATE_PATH = Path(__file__).parent / "benchmark-job.yaml"
JOBS_DIR      = Path(__file__).parent / "jobs"


def job_name(support: float, ntrans: int) -> str:
    return f"itemset-s{int(support * 1000):04d}-n{ntrans // 1000}k"


def render_job(support: float, ntrans: int) -> str:
    template = TEMPLATE_PATH.read_text()
    name = job_name(support, ntrans)
    rendered = (
        template
        .replace("itemset-SUPPORT-NTRANS", name)
        .replace('"SUPPORT"',              f'"{support}"')
        .replace('"NTRANS"',               f'"{ntrans}"')
        .replace("SUPPORT_NTRANS",         f"{support}_{ntrans}")
        # label values must be strings without quotes
        .replace('support: "SUPPORT"',     f'support: "{support}"')
        .replace('ntrans: "NTRANS"',       f'ntrans: "{ntrans}"')
    )
    return rendered


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--apply",   action="store_true", help="kubectl apply each job")
    parser.add_argument("--dry-run", action="store_true", help="print YAML, don't write")
    args = parser.parse_args()

    if not args.dry_run:
        JOBS_DIR.mkdir(parents=True, exist_ok=True)

    for support in SUPPORTS:
        for ntrans in SIZES:
            yaml_text = render_job(support, ntrans)
            name = job_name(support, ntrans)

            if args.dry_run:
                print(f"# ── {name} ─────────────────────")
                print(yaml_text)
                continue

            out_path = JOBS_DIR / f"{name}.yaml"
            out_path.write_text(yaml_text)
            print(f"Written: {out_path}")

            if args.apply:
                ret = subprocess.run(
                    ["kubectl", "apply", "-f", str(out_path)],
                    capture_output=True, text=True
                )
                if ret.returncode == 0:
                    print(f"  Applied: {ret.stdout.strip()}")
                else:
                    print(f"  ERROR: {ret.stderr.strip()}", file=sys.stderr)

    if args.apply and not args.dry_run:
        print("\nWatch jobs:")
        print("  kubectl get jobs -l app=gpu-itemset-sweep -w")
        print("\nFetch all results after completion:")
        print("  kubectl cp <results-pod>:/results ./results/")


if __name__ == "__main__":
    main()
