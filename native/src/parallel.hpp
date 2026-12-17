#pragma once

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavesleuth::detail {
using std::size_t;

// Keep the vector team fixed across stencil, preconditioner and reduction.
constexpr size_t block_size = 4096;
inline size_t blocks(size_t size) {
    return size/block_size + (size%block_size != 0);
}

inline int vector_threads(size_t n, int threads) {
    if (threads < 1) throw std::invalid_argument("Expected a positive thread limit");
#ifdef _OPENMP
    if (n > block_size && !omp_in_parallel()) {
        const int limit = std::min({threads, omp_get_num_procs(), omp_get_thread_limit()});
        return int(std::min(size_t(limit), blocks(n)));
    }
#else
    (void)n;
#endif
    return 1;
}

}  // namespace wavesleuth::detail
