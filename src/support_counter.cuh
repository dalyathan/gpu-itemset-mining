#pragma once
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>

// Launch the bitset support-counting kernel.
// d_transactions : device array [N × W] of uint64_t
// d_candidates   : device array [M × W] of uint64_t
// d_counts       : device array [M]     of int32_t  (output)
// N = number of transactions, M = number of candidates, W = uint64 words per bitset
void launch_support_counting(
    const uint64_t* d_transactions,
    const uint64_t* d_candidates,
    int32_t*        d_counts,
    int N, int M, int W,
    cudaStream_t stream = nullptr
);

// RAII wrapper: uploads transactions once, counts many candidate batches.
class DeviceSupportCounter {
public:
    DeviceSupportCounter(const uint64_t* h_transactions, int N, int W);
    ~DeviceSupportCounter();

    // h_candidates : host array [M × W]; returns host array [M] of counts.
    void count(const uint64_t* h_candidates, int32_t* h_out, int M) const;

    int N() const { return N_; }
    int W() const { return W_; }

private:
    uint64_t* d_trans_  = nullptr;
    int32_t*  d_counts_ = nullptr;  // scratch
    size_t    counts_capacity_ = 0;
    int N_, W_;
};
