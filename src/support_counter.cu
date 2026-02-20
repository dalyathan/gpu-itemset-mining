// GPU bitset support counting for Apriori frequent-itemset mining.
//
// Design
// ------
// After finding frequent 1-itemsets we remap items to 0..F-1, so each
// transaction fits in W = ceil(F/64) uint64 words.  For every candidate
// itemset C the support is the number of transactions T where
//     (T & C) == C
// (bitwise AND followed by equality, equivalent to "C ⊆ T").
//
// Grid: one block per candidate, block-width threads stride over all N
// transactions and accumulate a local count, then perform a two-level
// warp + shared-memory reduction.

#include "support_counter.cuh"
#include <nvtx3/nvToolsExt.h>
#include <cstdio>
#include <stdexcept>
#include <string>

// ─── Error-checking macro ───────────────────────────────────────────────────

#define CUDA_CHECK(call)                                                      \
    do {                                                                       \
        cudaError_t _e = (call);                                               \
        if (_e != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d  %s\n",                        \
                    __FILE__, __LINE__, cudaGetErrorString(_e));               \
            std::abort();                                                      \
        }                                                                      \
    } while (0)

// ─── Warp-level reduction helper ────────────────────────────────────────────

__device__ __forceinline__ int32_t warp_reduce_sum(int32_t v) {
    // Full-warp shuffle reduction (32 threads)
    v += __shfl_down_sync(0xffffffff, v, 16);
    v += __shfl_down_sync(0xffffffff, v,  8);
    v += __shfl_down_sync(0xffffffff, v,  4);
    v += __shfl_down_sync(0xffffffff, v,  2);
    v += __shfl_down_sync(0xffffffff, v,  1);
    return v;
}

// ─── Main kernel ────────────────────────────────────────────────────────────

// Block size must be a multiple of 32 (warp size).
// Shared memory: (blockDim.x / 32) int32 slots for per-warp sums.

__global__ void count_support_kernel(
    const uint64_t* __restrict__ transactions,  // [N × W]
    const uint64_t* __restrict__ candidates,    // [M × W]
    int32_t*                     support_counts, // [M]
    int N, int M, int W
) {
    const int cand_id = blockIdx.x;
    if (cand_id >= M) return;

    const uint64_t* const cand = candidates + (int64_t)cand_id * W;

    const int tid     = threadIdx.x;
    const int lane    = tid & 31;
    const int warp_id = tid >> 5;

    int32_t local_cnt = 0;

    // Each thread strides across all N transactions.
    for (int t = tid; t < N; t += blockDim.x) {
        const uint64_t* trans = transactions + (int64_t)t * W;
        bool contains = true;
        // Test C ⊆ T word-by-word; break early on first mismatch.
        for (int w = 0; w < W; ++w) {
            if ((trans[w] & cand[w]) != cand[w]) { contains = false; break; }
        }
        local_cnt += (int32_t)contains;
    }

    // Level-1: warp reduction.
    local_cnt = warp_reduce_sum(local_cnt);

    // Level-2: collect warp sums in shared memory, then reduce by first warp.
    extern __shared__ int32_t warp_sums[];   // [blockDim.x / 32]
    if (lane == 0) warp_sums[warp_id] = local_cnt;
    __syncthreads();

    if (warp_id == 0) {
        const int num_warps = blockDim.x >> 5;
        local_cnt = (lane < num_warps) ? warp_sums[lane] : 0;
        local_cnt = warp_reduce_sum(local_cnt);
        if (lane == 0) support_counts[cand_id] = local_cnt;
    }
}

// ─── Host launcher ──────────────────────────────────────────────────────────

void launch_support_counting(
    const uint64_t* d_transactions,
    const uint64_t* d_candidates,
    int32_t*        d_counts,
    int N, int M, int W,
    cudaStream_t stream
) {
    nvtxRangePushA("support_counting_kernel");

    const int BLOCK = 256;                      // 8 warps per block
    const int GRID  = M;                        // one block per candidate
    const int SMEM  = (BLOCK / 32) * sizeof(int32_t);  // warp-sum slots

    count_support_kernel<<<GRID, BLOCK, SMEM, stream>>>(
        d_transactions, d_candidates, d_counts, N, M, W
    );

    nvtxRangePop();
}

// ─── DeviceSupportCounter ───────────────────────────────────────────────────

DeviceSupportCounter::DeviceSupportCounter(const uint64_t* h_transactions, int N, int W)
    : N_(N), W_(W)
{
    nvtxRangePushA("DeviceSupportCounter::ctor");

    size_t trans_bytes = (size_t)N * W * sizeof(uint64_t);
    CUDA_CHECK(cudaMalloc(&d_trans_, trans_bytes));
    CUDA_CHECK(cudaMemcpy(d_trans_, h_transactions, trans_bytes,
                          cudaMemcpyHostToDevice));

    nvtxRangePop();
}

DeviceSupportCounter::~DeviceSupportCounter() {
    if (d_trans_)  cudaFree(d_trans_);
    if (d_counts_) cudaFree(d_counts_);
}

void DeviceSupportCounter::count(
    const uint64_t* h_candidates, int32_t* h_out, int M
) const {
    nvtxRangePushA("DeviceSupportCounter::count");

    // Grow candidate and output scratch buffers as needed.
    size_t cand_bytes  = (size_t)M * W_ * sizeof(uint64_t);
    size_t count_bytes = (size_t)M * sizeof(int32_t);

    uint64_t* d_cands = nullptr;
    CUDA_CHECK(cudaMalloc(&d_cands, cand_bytes));
    CUDA_CHECK(cudaMemcpy(d_cands, h_candidates, cand_bytes,
                          cudaMemcpyHostToDevice));

    // Allocate device output (avoid realloc on small batches).
    int32_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_out, count_bytes));

    launch_support_counting(d_trans_, d_cands, d_out, N_, M, W_);
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(h_out, d_out, count_bytes, cudaMemcpyDeviceToHost));

    cudaFree(d_cands);
    cudaFree(d_out);

    nvtxRangePop();
}
