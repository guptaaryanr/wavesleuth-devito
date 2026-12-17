// Standalone x86-64 Linux probes. See docs/phase2/hardware.md for the protocol.
#include <immintrin.h>
#include <omp.h>
#include <sched.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <memory>
#include <vector>

namespace {
constexpr std::size_t n = 1u << 24;  // Three 64 MiB arrays exceed the last-level cache.
constexpr int passes = 3;
constexpr int iterations = 1 << 22;

// Eight independent recurrences keep arithmetic in registers. Explicit FMA
// is confined to this throughput probe. Each vector instruction counts 16 FLOP.
float arithmetic(int worker) {
    const __m256 scale = _mm256_set1_ps(0.99999994f);
    const __m256 bias = _mm256_setr_ps(.01f, .02f, .03f, .04f, .05f, .06f, .07f, .08f);
    __m256 acc[8];
    for (int j = 0; j < 8; ++j) acc[j] = _mm256_set1_ps(float(worker + j));
    for (int i = 0; i < iterations; ++i) {
        for (auto& x : acc) x = _mm256_fmadd_ps(x, scale, bias);
    }
    __m256 sum = _mm256_setzero_ps();
    for (auto x : acc) sum = _mm256_add_ps(sum, x);
    float lanes[8];
    _mm256_storeu_ps(lanes, sum);
    float total = 0;
    for (float x : lanes) total += x;
    return total;
}
}  // namespace

int main() {
    auto a = std::make_unique_for_overwrite<float[]>(n);
    auto b = std::make_unique_for_overwrite<float[]>(n);
    auto c = std::make_unique_for_overwrite<float[]>(n);
    const int threads = omp_get_max_threads();
    // On this WSL host a full-team barrier can cost milliseconds.
    const int barriers = threads > 16 ? 64 : 2048;
    std::vector<int> cpus(threads);
    int actual = 0;
    #pragma omp parallel
    {
        #pragma omp single
        actual = omp_get_num_threads();
        #pragma omp for schedule(static)
        for (std::size_t i = 0; i < n; ++i) {
            a[i] = 0.0f;
            b[i] = 1.0f;
            c[i] = 2.0f;
        }
    }
    if (actual != threads) {
        std::cerr << "Unexpected team size. Check OMP_DYNAMIC and OMP_THREAD_LIMIT.\n";
        return 1;
    }
    std::cout << "threads,trial,triad_ms,GB_s,fma_ms,GFLOP_s,barriers,barrier_us,guest_cpus\n"
              << std::setprecision(9);
    for (int trial = 0; trial <= 9; ++trial) {
        const double start = omp_get_wtime();
        #pragma omp parallel
        {
            for (int pass = 0; pass < passes; ++pass) {
                #pragma omp for simd schedule(static)
                for (std::size_t i = 0; i < n; ++i) a[i] = b[i] + 3.0f * c[i];
            }
        }
        const double memory = omp_get_wtime() - start;

        double sum = 0;
        const double begin_compute = omp_get_wtime();
        #pragma omp parallel reduction(+:sum)
        {
            const int id = omp_get_thread_num();
            cpus[id] = sched_getcpu();
            sum += arithmetic(id);
        }
        const double compute = omp_get_wtime() - begin_compute;
        if (!std::isfinite(sum) || sum <= 0) return 1;

        const double begin_wait = omp_get_wtime();
        #pragma omp parallel
        {
            for (int i = 0; i < barriers; ++i) {
                #pragma omp barrier
            }
        }
        const double wait = omp_get_wtime() - begin_wait;
        if (!trial) continue;  // Warm up all three probes before collecting samples.
        std::cout << threads << ',' << trial << ',' << memory * 1e3 << ','
                  << (12.0 * n * passes / memory / 1e9) << ',' << compute * 1e3 << ','
                  << (16.0 * 8 * iterations * threads / compute / 1e9) << ','
                  << barriers << ',' << wait * 1e6 / barriers << ',';
        for (int i = 0; i < threads; ++i) std::cout << (i ? " " : "") << cpus[i];
        std::cout << '\n';
    }
    return std::all_of(a.get(), a.get() + n, [](float x) { return x == 7.0f; }) ? 0 : 1;
}
