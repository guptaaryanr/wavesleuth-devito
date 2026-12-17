// CUDA calibration independent of the WaveSleuth solver. See docs/phase3/hardware.md.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA(call) check((call), #call)

int attribute(cudaDeviceAttr key) {
    int value;
    CUDA(cudaDeviceGetAttribute(&value, key, 0));
    return value;
}

constexpr int count = 1 << 25;
constexpr int threads = 256;
constexpr size_t bytes = count * sizeof(float);

__global__ void copy_field(const float* a, float* b) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) b[i] = a[i];
}

__global__ void triad(const float* a, const float* b, float* c) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) c[i] = a[i] + 3.0f * b[i];
}

template<class T>
__global__ void arithmetic(int iterations, T* result) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    T x[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) x[j] = T(i % 32 + j + 1);
    #pragma unroll 4
    for (int k = 0; k < iterations; ++k) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if constexpr (sizeof(T) == 4) x[j] = __fmaf_rn(x[j], 0.99999f, float(j + 1));
            else x[j] = __fma_rn(x[j], 0.99999, double(j + 1));
        }
    }
    T sum = 0;
    for (T v : x) sum += v;
    result[i] = sum;
}
}  // namespace

int main() {
    CUDA(cudaSetDevice(0));
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    size_t available, total;
    CUDA(cudaMemGetInfo(&available, &total));
    std::fprintf(stderr, "%s sm_%d%d, SMs=%d, memory=%zu/%zu free bytes, bus_bits=%d, "
                 "memory_kHz=%d, core_kHz=%d, FP32_to_FP64=%d, async_engines=%d\n",
                 p.name, p.major, p.minor, p.multiProcessorCount, available, total, p.memoryBusWidth,
                 attribute(cudaDevAttrMemoryClockRate), attribute(cudaDevAttrClockRate),
                 attribute(cudaDevAttrSingleToDoublePrecisionPerfRatio), p.asyncEngineCount);
    std::fprintf(stderr, "warp=%d, threads_block=%d, threads_SM=%d, blocks_SM=%d, regs_block=%d, "
                 "regs_SM=%d, L2=%d, shared_block=%zu, optin_block=%zu, shared_SM=%zu bytes\n",
                 p.warpSize, p.maxThreadsPerBlock, p.maxThreadsPerMultiProcessor,
                 attribute(cudaDevAttrMaxBlocksPerMultiprocessor), p.regsPerBlock, p.regsPerMultiprocessor,
                 p.l2CacheSize, p.sharedMemPerBlock, p.sharedMemPerBlockOptin, p.sharedMemPerMultiprocessor);

    const int blocks = 16 * p.multiProcessorCount;
    const int lanes = blocks * threads;
    constexpr int reps32 = 32768;
    constexpr int reps64 = 512;
    float *a, *b, *c, *fp32, *pinned;
    double* fp64;
    CUDA(cudaMalloc(&a, bytes));
    CUDA(cudaMalloc(&b, bytes));
    CUDA(cudaMalloc(&c, bytes));
    CUDA(cudaMalloc(&fp32, lanes * sizeof(float)));
    CUDA(cudaMalloc(&fp64, lanes * sizeof(double)));
    CUDA(cudaMallocHost(&pinned, bytes));
    std::vector<float> pageable(count);
    for (int i = 0; i < count; ++i) pageable[i] = pinned[i] = float(1 + i % 1024);
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    std::puts("trial,probe,bytes,flop,event_ms,wall_ms");
    for (int trial = -2; trial <= 9; ++trial) {
        auto measure = [&](const char* name, size_t traffic, size_t work, auto enqueue) {
            using Clock = std::chrono::steady_clock;
            const auto begin = Clock::now();
            CUDA(cudaEventRecord(start));
            enqueue();
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            const auto wall = std::chrono::duration<double, std::milli>(Clock::now() - begin);
            float elapsed;
            CUDA(cudaEventElapsedTime(&elapsed, start, stop));
            if (trial > 0)
                std::printf("%d,%s,%zu,%zu,%.9g,%.9g\n", trial, name, traffic, work, elapsed, wall.count());
        };
        auto transfers = [&](float* host, const char* send, const char* receive) {
            measure(send, bytes, 0, [&] { CUDA(cudaMemcpyAsync(a, host, bytes, cudaMemcpyHostToDevice)); });
            measure(receive, bytes, 0, [&] { CUDA(cudaMemcpyAsync(host, a, bytes, cudaMemcpyDeviceToHost)); });
        };
        transfers(pageable.data(), "pageable_h2d", "pageable_d2h");
        transfers(pinned, "pinned_h2d", "pinned_d2h");
        measure("copy", 2 * bytes, 0, [&] { copy_field<<<count / threads, threads>>>(a, b); });
        measure("triad", 3 * bytes, 2 * count, [&] { triad<<<count / threads, threads>>>(a, b, c); });
        measure("fma32", 0, size_t(lanes) * reps32 * 16,
                [&] { arithmetic<<<blocks, threads>>>(reps32, fp32); });
        measure("fma64", 0, size_t(lanes) * reps64 * 16,
                [&] { arithmetic<<<blocks, threads>>>(reps64, fp64); });
    }
    CUDA(cudaMemcpy(pageable.data(), c, bytes, cudaMemcpyDeviceToHost));
    for (int i = 0; i < count; ++i)
        if (pageable[i] != 4.0f * (1 + i % 1024)) return EXIT_FAILURE;
    auto verify = [=]<class T>(const T* device) {
        std::vector<T> values(lanes);
        CUDA(cudaMemcpy(values.data(), device, lanes * sizeof(T), cudaMemcpyDeviceToHost));
        return std::all_of(values.begin(), values.end(), [](T v) { return std::isfinite(v) && v > 0; });
    };
    if (!verify(fp32) || !verify(fp64)) return EXIT_FAILURE;
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    CUDA(cudaFreeHost(pinned));
    CUDA(cudaFree(fp64));
    CUDA(cudaFree(fp32));
    CUDA(cudaFree(c));
    CUDA(cudaFree(b));
    CUDA(cudaFree(a));
}
