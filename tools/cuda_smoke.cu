// Standalone CUDA environment check. Build instructions in docs/phase0/cuda.md.
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

static void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s failed: %s\n", operation, cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}
#define CUDA_CHECK(call) check((call), #call)

__global__ void transform(float* values, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        values[i] = 2.0f * values[i] + 1.0f;
    }
}

int main() {
    CUDA_CHECK(cudaSetDevice(0));
    cudaDeviceProp device{};
    CUDA_CHECK(cudaGetDeviceProperties(&device, 0));
    size_t available, total;
    CUDA_CHECK(cudaMemGetInfo(&available, &total));
    constexpr size_t mib = 1 << 20;
    std::printf("%s, sm_%d%d, %d SMs, %zu/%zu MiB free\n", device.name, device.major,
                device.minor, device.multiProcessorCount, available / mib, total / mib);

    constexpr int threads = 256;
    constexpr int count = 65537;  // Exercise the bounds check in the last block.
    constexpr size_t bytes = count * sizeof(float);
    std::vector<float> host(count);
    for (int i = 0; i < count; ++i) {
        host[i] = static_cast<float>(i);
    }

    float* buffer = nullptr;
    CUDA_CHECK(cudaMalloc(&buffer, bytes));
    CUDA_CHECK(cudaMemcpy(buffer, host.data(), bytes, cudaMemcpyHostToDevice));
    transform<<<(count + threads - 1) / threads, threads>>>(buffer, count);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host.data(), buffer, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(buffer));

    for (int i = 0; i < count; ++i) {
        const float expected = static_cast<float>(2 * i + 1);  // Exactly representable.
        if (host[i] != expected) {
            std::fprintf(stderr, "Mismatch at %d: got %g, expected %g\n", i, host[i], expected);
            return EXIT_FAILURE;
        }
    }
    std::printf("PASS: %d FP32 values, %zu bytes each way\n", count, bytes);
}
