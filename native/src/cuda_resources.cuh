#pragma once

#include <cuda_runtime.h>
#ifdef WAVESLEUTH_CUDA_GUARDS
#include "cuda_guards.cuh"
#endif

#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace wavesleuth::cuda_detail {

using std::size_t;

inline void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA ") + operation + ": " + cudaGetErrorString(status));
}

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "create stream"); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(handle); }
};

// Never unwind past borrowed host spans while a copy might still use them.
struct Pending {
    cudaStream_t stream;
    void finish() {
        check(cudaStreamSynchronize(stream), "complete stream");
        stream = nullptr;
    }
    ~Pending() { if (stream) cudaStreamSynchronize(stream); }
};

template<class T>
struct Buffer {
    T* data{};
    size_t size{};
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (!data) return;
#ifdef WAVESLEUTH_CUDA_GUARDS
        cuda_guards::release(data, size * sizeof(T));
#else
        cudaFree(data);
#endif
    }
    void allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("CUDA allocation size overflows");
#ifdef WAVESLEUTH_CUDA_GUARDS
        if (n) check(cuda_guards::allocate(data, n * sizeof(T)), "allocate guarded device buffer");
#else
        if (n) check(cudaMalloc(&data, n * sizeof(T)), "allocate device buffer");
#endif
        size = n;
    }
    void upload(std::span<const T> values, cudaStream_t s) const {
        check(cudaMemcpyAsync(data, values.data(), values.size_bytes(), cudaMemcpyHostToDevice, s),
              "upload");
    }
    void download(std::span<T> values, cudaStream_t s) const {
        check(cudaMemcpyAsync(values.data(), data, values.size_bytes(), cudaMemcpyDeviceToHost, s),
              "download");
    }
    void clear(cudaStream_t s) const {
#ifdef WAVESLEUTH_CUDA_GUARDS
        if (std::is_floating_point_v<T> && cuda_guards::fault("skip-clear")) return;
#endif
        check(cudaMemsetAsync(data, 0, size * sizeof(T), s), "zero device buffer");
    }
};

}  // namespace wavesleuth::cuda_detail
