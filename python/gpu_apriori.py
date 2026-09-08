"""
GPU-accelerated Apriori frequent-itemset mining.

Algorithm overview
------------------
1. Find frequent 1-itemsets on CPU (single pass, O(total_items)).
2. Remap the F frequent items to 0..F-1; build a uint64 bitset matrix
   of shape [N, W] where W = ceil(F/64).  Transaction bitsets are
   uploaded once to the GPU via SupportCounter.
3. For k = 2, 3, ...:
   a. Generate Fk-1 × Fk-1 candidates on CPU (Apriori join + prune).
   b. Encode candidates as [M, W] bitsets and call SupportCounter.count().
   c. Keep candidates whose support ≥ min_count.

Memory usage
------------
F ≈ 2 000 items at 0.4 % support on Kosarak → W = 32 words
N = 990 000 transactions → 32 × 8 × 990 000 ≈ 253 MB on GPU (fits A100/V100)
"""

from __future__ import annotations
import time
import sys
import numpy as np
from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Tuple

try:
    import gpu_mining_ext as _ext
    HAS_GPU = True
except ImportError:
    HAS_GPU = False
    _ext = None


# ─── I/O ────────────────────────────────────────────────────────────────────

def load_transactions(path: str, max_transactions: int | None = None) -> List[List[int]]:
    """Read a whitespace-separated transaction file (one transaction per line)."""
    transactions: List[List[int]] = []
    with open(path) as fh:
        for i, line in enumerate(fh):
            if max_transactions is not None and i >= max_transactions:
                break
            items = list(map(int, line.strip().split()))
            if items:
                transactions.append(items)
    return transactions


# ─── Bitset encoding ─────────────────────────────────────────────────────────

def build_transaction_bits(
    transactions: List[List[int]],
    item_to_col: Dict[int, int],
    W: int,
) -> np.ndarray:
    """Return uint64 array of shape [N, W]."""
    N = len(transactions)
    matrix = np.zeros((N, W), dtype=np.uint64)
    for i, trans in enumerate(transactions):
        for item in trans:
            col = item_to_col.get(item)
            if col is not None:
                matrix[i, col >> 6] |= np.uint64(1) << np.uint64(col & 63)
    return matrix


def itemsets_to_bits(
    itemsets: List[frozenset],
    item_to_col: Dict[int, int],
    W: int,
) -> np.ndarray:
    """Return uint64 array of shape [M, W]."""
    M = len(itemsets)
    matrix = np.zeros((M, W), dtype=np.uint64)
    for i, iset in enumerate(itemsets):
        for item in iset:
            col = item_to_col[item]
            matrix[i, col >> 6] |= np.uint64(1) << np.uint64(col & 63)
    return matrix


# ─── Candidate generation ────────────────────────────────────────────────────

def generate_candidates(
    freq_itemsets: List[frozenset], k: int
) -> List[frozenset]:
    """
    Apriori Fk-1 × Fk-1 join: two sets that share the same k-2 prefix
    (lexicographic order) are joined; the result is pruned by checking
    that every (k-1)-subset of the candidate is frequent.
    """
    freq_set = set(freq_itemsets)
    sorted_all = [sorted(fs) for fs in freq_itemsets]
    candidates: set[frozenset] = set()

    for i in range(len(sorted_all)):
        for j in range(i + 1, len(sorted_all)):
            a, b = sorted_all[i], sorted_all[j]
            if a[:-1] != b[:-1]:
                # Lexicographic order: once prefixes diverge, no later j matches.
                break
            cand = frozenset(a) | frozenset(b)
            # Prune: every (k-1)-subset must be frequent.
            if all(frozenset(sub) in freq_set for sub in combinations(cand, k - 1)):
                candidates.add(cand)

    return list(candidates)


# ─── Main algorithm ──────────────────────────────────────────────────────────

def mine_gpu(
    transactions: List[List[int]],
    min_support: float,
    verbose: bool = True,
) -> Tuple[List[Tuple[frozenset, int]], Dict[str, float]]:
    """
    Returns (frequent_itemsets, timings).
    frequent_itemsets : list of (frozenset, support_count)
    timings           : dict of phase → seconds
    """
    if not HAS_GPU:
        raise RuntimeError(
            "gpu_mining_ext not found — build the extension first:\n"
            "  cmake -B build && cmake --build build"
        )

    t_total = time.perf_counter()
    timings: Dict[str, float] = {}

    N = len(transactions)
    min_count = int(np.ceil(min_support * N))

    if verbose:
        print(f"Transactions: {N:,}  |  min_support={min_support:.4f}"
              f"  |  min_count={min_count:,}")

    # ── Phase 1: frequent 1-itemsets (CPU) ───────────────────────────────────
    t0 = time.perf_counter()
    item_counts: Dict[int, int] = defaultdict(int)
    for trans in transactions:
        for item in trans:
            item_counts[item] += 1

    freq_1 = {item for item, cnt in item_counts.items() if cnt >= min_count}
    item_to_col = {item: col for col, item in enumerate(sorted(freq_1))}
    F = len(freq_1)
    W = (F + 63) >> 6  # ceil(F / 64)
    timings["phase1_cpu"] = time.perf_counter() - t0

    if verbose:
        print(f"  Frequent 1-itemsets: {F:,}  |  bitset words W={W}")

    # ── Phase 2: build transaction bitset matrix + upload to GPU ─────────────
    t0 = time.perf_counter()
    trans_bits = build_transaction_bits(transactions, item_to_col, W)
    counter = _ext.SupportCounter(trans_bits)   # single upload
    timings["upload_transactions"] = time.perf_counter() - t0

    # Seed with frequent 1-itemsets
    all_frequent: List[Tuple[frozenset, int]] = [
        (frozenset([item]), cnt)
        for item, cnt in item_counts.items()
        if cnt >= min_count
    ]
    freq_prev = [frozenset([item]) for item in freq_1]

    k = 2
    while freq_prev:
        # ── Candidate generation ─────────────────────────────────────────────
        t0 = time.perf_counter()
        candidates = generate_candidates(freq_prev, k)
        timings.setdefault("candidate_gen", 0.0)
        timings["candidate_gen"] += time.perf_counter() - t0

        if not candidates:
            break

        if verbose:
            print(f"  k={k}: {len(candidates):,} candidates", end="", flush=True)

        # ── GPU support counting ──────────────────────────────────────────────
        t0 = time.perf_counter()
        cand_bits = itemsets_to_bits(candidates, item_to_col, W)
        counts = counter.count(cand_bits)          # np.ndarray[int32]
        timings.setdefault("gpu_kernel", 0.0)
        timings["gpu_kernel"] += time.perf_counter() - t0

        # Filter
        freq_k = [
            cand for cand, cnt in zip(candidates, counts)
            if cnt >= min_count
        ]
        for cand, cnt in zip(candidates, counts):
            if cnt >= min_count:
                all_frequent.append((cand, int(cnt)))

        if verbose:
            print(f"  →  {len(freq_k):,} frequent")

        freq_prev = freq_k
        k += 1

    timings["total"] = time.perf_counter() - t_total
    return all_frequent, timings
