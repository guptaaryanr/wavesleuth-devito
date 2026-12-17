#pragma once

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace wavesleuth::cuda_guards {

constexpr std::size_t pad = 4096;  // Preserve cudaMalloc alignment.

inline bool fault(const char* name) {
    const char* option = std::getenv("WAVESLEUTH_CUDA_TEST_FAULT");
    return option && std::strcmp(option, name) == 0;
}

// Buffer destruction may be unwinding an exception. Fail without throwing.
[[noreturn]] inline void fail(const char* message) {
    std::fprintf(stderr, "CUDA guard failure. %s\n", message);
    std::fflush(stderr);
    std::_Exit(86);
}

inline void require(cudaError_t status) {
    if (status != cudaSuccess) fail(cudaGetErrorString(status));
}

template<class T>
cudaError_t allocate(T*& data, std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - 2 * pad)
        throw std::overflow_error("Guarded CUDA allocation size overflows");
    unsigned char* base{};
    const auto status = cudaMalloc(&base, bytes + 2 * pad);
    if (status != cudaSuccess) return status;
    require(cudaMemset(base, 0xa5, pad));
    require(cudaMemset(base + pad, 0xff, bytes));  // NaN in FP32 and FP64.
    require(cudaMemset(base + pad + bytes, 0x5a, pad));
    require(cudaDeviceSynchronize());  // Solver streams are nonblocking.
    data = reinterpret_cast<T*>(base + pad);
    return cudaSuccess;
}

static __global__ void corrupt(unsigned char* cell) {
    *cell = 0;
}

inline void release(void* data, std::size_t bytes) {
    auto* first = static_cast<unsigned char*>(data);
    require(cudaDeviceSynchronize());
    // Negative controls write one byte outside the payload, inside cudaMalloc.
    if (fault("prefix")) corrupt<<<1, 1>>>(first - 1);
    if (fault("suffix")) corrupt<<<1, 1>>>(first + bytes);
    require(cudaGetLastError());
    unsigned char guard[pad];
    require(cudaMemcpy(guard, first - pad, pad, cudaMemcpyDeviceToHost));
    for (auto byte : guard) if (byte != 0xa5) fail("prefix overwritten");
    require(cudaMemcpy(guard, first + bytes, pad, cudaMemcpyDeviceToHost));
    for (auto byte : guard) if (byte != 0x5a) fail("suffix overwritten");
    require(cudaFree(first - pad));
}

}  // namespace wavesleuth::cuda_guards
