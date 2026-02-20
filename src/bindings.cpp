// pybind11 bindings for GPU support counting.
//
// Exposes:
//   count_support(transactions, candidates) -> np.ndarray[int32]
//   SupportCounter class (keeps transactions on GPU between calls)

#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <stdexcept>
#include "support_counter.cuh"

namespace py = pybind11;

// ─── Helpers ────────────────────────────────────────────────────────────────

static void check_shape(const py::array_t<uint64_t>& a, const char* name, int ndim) {
    if (a.ndim() != ndim)
        throw std::invalid_argument(
            std::string(name) + " must be " + std::to_string(ndim) + "-D");
}

// ─── Stateless one-shot call ─────────────────────────────────────────────────

static py::array_t<int32_t> count_support(
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> transactions,
    py::array_t<uint64_t, py::array::c_style | py::array::forcecast> candidates
) {
    check_shape(transactions, "transactions", 2);
    check_shape(candidates,   "candidates",   2);

    int N = (int)transactions.shape(0);
    int W = (int)transactions.shape(1);
    int M = (int)candidates.shape(0);

    if ((int)candidates.shape(1) != W)
        throw std::invalid_argument(
            "transactions and candidates must have the same word-width W");

    DeviceSupportCounter ctr(transactions.data(), N, W);

    auto out = py::array_t<int32_t>(M);
    ctr.count(candidates.data(), out.mutable_data(), M);
    return out;
}

// ─── Stateful class: upload once, count many batches ─────────────────────────

struct PySupportCounter {
    explicit PySupportCounter(
        py::array_t<uint64_t, py::array::c_style | py::array::forcecast> transactions
    ) {
        check_shape(transactions, "transactions", 2);
        int N = (int)transactions.shape(0);
        int W = (int)transactions.shape(1);
        impl_ = std::make_unique<DeviceSupportCounter>(transactions.data(), N, W);
    }

    py::array_t<int32_t> count(
        py::array_t<uint64_t, py::array::c_style | py::array::forcecast> candidates
    ) {
        check_shape(candidates, "candidates", 2);
        if ((int)candidates.shape(1) != impl_->W())
            throw std::invalid_argument("candidates word-width mismatch");
        int M = (int)candidates.shape(0);
        auto out = py::array_t<int32_t>(M);
        impl_->count(candidates.data(), out.mutable_data(), M);
        return out;
    }

    int num_transactions() const { return impl_->N(); }
    int num_words()        const { return impl_->W(); }

private:
    std::unique_ptr<DeviceSupportCounter> impl_;
};

// ─── Module ─────────────────────────────────────────────────────────────────

PYBIND11_MODULE(gpu_mining_ext, m) {
    m.doc() = "GPU-accelerated itemset support counting via CUDA bitset kernels";

    m.def("count_support", &count_support,
        py::arg("transactions"), py::arg("candidates"),
        R"(Count support for M candidate itemsets against N transactions.

Both arrays encode itemsets as bitsets of W uint64 words.
Item j is present if bit (j%64) of word (j//64) is set.

Args:
    transactions: np.ndarray[uint64], shape [N, W]
    candidates:   np.ndarray[uint64], shape [M, W]

Returns:
    np.ndarray[int32], shape [M]  — per-candidate support counts
)");

    py::class_<PySupportCounter>(m, "SupportCounter", R"(
Keeps transactions on the GPU between multiple candidate batches.
Avoids re-uploading the transaction matrix for each Apriori level.

Usage::

    ctr = SupportCounter(trans_bits)
    for cand_bits in levels:
        counts = ctr.count(cand_bits)
)")
        .def(py::init<py::array_t<uint64_t, py::array::c_style>>(),
             py::arg("transactions"),
             "Upload transactions to GPU memory.")
        .def("count", &PySupportCounter::count,
             py::arg("candidates"),
             "Count support for each candidate (host→device→kernel→host).")
        .def_property_readonly("num_transactions", &PySupportCounter::num_transactions)
        .def_property_readonly("num_words",        &PySupportCounter::num_words);
}
