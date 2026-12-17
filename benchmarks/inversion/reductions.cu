// Numerical experiment only. See reductions.py for the trace source and input layout.
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

template<class T>
struct Sums {
    T xx, yy, xy, residual;

    // Form terms in double. Round just the running totals to the chosen precision.
    __device__ void add(double a, double b, double c, double d) {
        xx += a;
        yy += b;
        xy += c;
        residual += d;
    }

    __device__ void sample(double x, double y) {
        add(x * x, y * y, x * y, (x - y) * (x - y));
    }
};

template<class T>
__global__ void reduce(const float* data, std::size_t n, std::size_t nt, std::size_t nr,
                       bool channels, double2* scores) {
    const auto* candidate = data + (blockIdx.x + 1) * n;
    const auto lane = threadIdx.x;
    Sums<T> local{};
    if (channels) {
        for (std::size_t c = lane; c < n / nt; c += blockDim.x) {
            Sums<T> sum{};
            const auto start = (c / nr) * nt * nr + c % nr;
            for (std::size_t t = 0; t < nt; ++t) {
                const auto i = start + t * nr;
                sum.sample(data[i], candidate[i]);
            }
            local.add(sum.xx, sum.yy, sum.xy, sum.residual);
        }
    } else {
        for (std::size_t i = lane; i < n; i += blockDim.x)
            local.sample(data[i], candidate[i]);
    }
    __shared__ Sums<T> sums[256];
    sums[lane] = local;
    for (auto stride = blockDim.x / 2; stride; stride /= 2) {
        __syncthreads();
        if (lane < stride) {
            const auto& p = sums[lane + stride];
            sums[lane].add(p.xx, p.yy, p.xy, p.residual);
        }
    }
    if (lane == 0) {
        const auto& s = sums[0];
        const double norm = sqrt(double(s.xx)) * sqrt(double(s.yy));
        scores[blockIdx.x] = make_double2(s.residual / (s.xx + 1e-12), 1. - s.xy / (norm + 1e-12));
    }
}
}  // namespace

int main() {
    std::uint32_t shape[4];
    if (std::fread(shape, sizeof(*shape), 4, stdin) != 4 || shape[0] < 2) return EXIT_FAILURE;
    std::size_t count = 1;
    for (auto d : shape) {
        if (!d || d > SIZE_MAX / sizeof(float) / count) return EXIT_FAILURE;
        count *= d;
    }
    const std::size_t rows = shape[0], n = count / rows, nt = shape[2], nr = shape[3];
    std::vector<float> traces(count);
    if (std::fread(traces.data(), sizeof(float), traces.size(), stdin) != traces.size())
        return EXIT_FAILURE;
    std::vector<double2> scores(rows - 1);
    float* data;
    double2* output;
    check(cudaMalloc(&data, traces.size() * sizeof(float)));
    check(cudaMalloc(&output, scores.size() * sizeof(double2)));
    check(cudaMemcpy(data, traces.data(), traces.size() * sizeof(float), cudaMemcpyHostToDevice));
    for (int bits : {32, 64}) {
        for (int lanes : {1, 32, 256, 128}) {
            const bool channels = lanes == 128;
            if (bits == 32) reduce<float><<<rows - 1, lanes>>>(data, n, nt, nr, channels, output);
            else reduce<double><<<rows - 1, lanes>>>(data, n, nt, nr, channels, output);
            check(cudaGetLastError());
            check(cudaMemcpy(scores.data(), output, scores.size() * sizeof(double2), cudaMemcpyDeviceToHost));
            for (auto score : scores)
                std::printf("%d,%d,%d,%.17g,%.17g\n", bits, lanes, channels, score.x, score.y);
        }
    }
    check(cudaFree(output));
    check(cudaFree(data));
}
