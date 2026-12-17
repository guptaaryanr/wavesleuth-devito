// One case per process so the resident memory high-water mark belongs to that case.
#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace {
struct Allocations {
    std::size_t calls{};
    std::size_t bytes{};
};
thread_local Allocations allocations;

Allocations since(Allocations before) {
    return {allocations.calls - before.calls, allocations.bytes - before.bytes};
}
}  // namespace

// Count ordinary vector allocations on the calling thread in this executable only.
void* operator new(std::size_t bytes) {
    void* p = std::malloc(bytes == 0 ? 1 : bytes);
    if (!p) throw std::bad_alloc{};
    ++allocations.calls;
    allocations.bytes += bytes;
    return p;
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace wavesleuth;
using Samples = std::array<double, 16>;

long peak_rss_kib() {
    // Unlike ru_maxrss, this high-water mark belongs to the current executable.
    std::ifstream status("/proc/self/status");
    std::string key;
    long kib;
    while (status >> key)
        if (key == "VmHWM:" && status >> kib) return kib;
    return -1;
}

double milliseconds(auto operation) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    operation();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

// Median of all samples, or the median of one half for quartiles.
double quantile(Samples values, std::size_t quarter = 2) {
    std::sort(values.begin(), values.end());
    const auto i = values.size() * quarter / 4;
    return (values[i - 1] + values[i]) / 2;
}

ForwardConfig problem(std::string_view name) {
    const bool larger = name == "medium";
    const std::size_t n = larger ? 192 : 52;
    Scheme scheme{{{n, n}, 1, 1}, larger ? 0.00075 : 0.0015, 4, Boundary::sponge, 5, 12};
    Acquisition geometry;
    geometry.mode = ShotMode::sequential;
    // The circle-easy acquisition stores coordinates rounded to float32.
    geometry.sources = {{.18f, .18f}, {.82f, .18f}, {.18f, .72f}};
    if (name == "dense") {
        for (int i = 0; i < 32; ++i)
            for (int j = 0; j < 32; ++j)
                geometry.receivers.push_back({(i + .5) / 32, (j + .5) / 32});
    } else {
        geometry.receivers = {{.2f, .84f}, {.4f, .84f}, {.6f, .84f}, {.8f, .84f},
                              {.88f, .3f}, {.88f, .5f}, {.88f, .7f},
                              {.12f, .34f}, {.12f, .54f}, {.12f, .74f}};
    }
    return {scheme, larger ? 720u : 360u, 18, std::move(geometry)};
}

template<class Real>
void benchmark(std::string_view name, std::string_view precision, std::string_view fp_mode) {
    const auto config = problem(name);
    const auto n = config.scheme.grid.shape.nx;
    std::vector<Real> velocity(n * n, 1.5);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            const double x = double(i) / (n - 1) - .55;
            const double z = double(j) / (n - 1) - .52;
            if (x * x + z * z <= .12 * .12) velocity[i * n + j] = 2.2f;
        }
    }

    std::optional<ForwardSolver<Real>> solver;
    Samples setup{}, sampled{}, bare{}, delta{};
    Allocations init;
    for (auto& duration : setup) {
        solver.reset();  // Keep destruction outside the constructor timing.
        const auto before = allocations;
        duration = milliseconds([&] { solver.emplace(config); });
        init = since(before);
    }
    ForwardResult<Real> output, without;
    auto run = [&] { solver->run(velocity, output); };
    auto skip = [&] { solver->run(velocity, without, false); };
    auto mark = allocations;
    const double first_ms = milliseconds(run);
    const auto first = since(mark);
    skip();

    mark = allocations;
    for (std::size_t i = 0; i < sampled.size(); ++i) {
        // Alternate order so neither mode is always the second call.
        if (i % 2 == 0) {
            sampled[i] = milliseconds(run);
            bare[i] = milliseconds(skip);
        } else {
            bare[i] = milliseconds(skip);
            sampled[i] = milliseconds(run);
        }
        delta[i] = sampled[i] - bare[i];
    }
    const auto warm = since(mark);
    const long peak = peak_rss_kib();
    const auto nr = config.acquisition.receivers.size();
    double sumsq = 0;
    for (double v : output.traces) sumsq += v * v;
    if (!without.traces.empty() || output.traces.size() != solver->gathers() * config.nt * nr ||
        !std::isfinite(sumsq) || sumsq == 0) {
        throw std::runtime_error("Invalid benchmark traces");
    }
    const auto steps = solver->gathers() * (config.nt - 2);
    const double ms = quantile(sampled);
    const double rate = 1000 * steps / ms;
    std::cout << "case,precision,n,nt,receivers,steps,pairs,setup_us,setup_calls,setup_bytes,"
                 "first_ms,first_calls,first_bytes,warm_calls,warm_bytes,peak_rss_kib,"
                 "sampled_ms,q1_ms,q3_ms,bare_ms,delta_ms,delta_q1_ms,delta_q3_ms,"
                 "us_per_step,steps_per_s,mupdates_per_s,trace_l2,fp_mode\n"
              << std::setprecision(9) << name << ',' << precision << ',' << n << ',' << config.nt
              << ',' << nr << ',' << steps << ',' << sampled.size() << ','
              << 1000 * quantile(setup) << ',' << init.calls << ',' << init.bytes << ','
              << first_ms << ',' << first.calls << ','
              << first.bytes << ',' << warm.calls << ',' << warm.bytes << ',' << peak << ','
              << ms << ',' << quantile(sampled, 1) << ',' << quantile(sampled, 3) << ','
              << quantile(bare) << ',' << quantile(delta) << ',' << quantile(delta, 1) << ','
              << quantile(delta, 3) << ',' << 1000 * ms / steps << ',' << rate << ','
              << rate * n * n / 1e6 << ',' << std::sqrt(sumsq) << ',' << fp_mode << '\n';
}
}  // namespace

int main(int argc, char** argv) {
    const std::string_view name = argc > 1 ? argv[1] : "";
    const std::string_view precision = argc > 2 ? argv[2] : "";
    const bool flush = argc == 4 && std::string_view(argv[3]) == "--flush-subnormals";
    if ((argc != 3 && !flush) || (name != "small" && name != "medium" && name != "dense") ||
        (precision != "float" && precision != "double")) {
        std::cerr << "Usage: wavesleuth_bench {small|medium|dense} {float|double} [--flush-subnormals]\n";
        return 2;
    }

    // Diagnostic only. A fresh process runs each case. Leave the default mode untouched.
    std::string_view mode = "platform_default";
#if defined(__x86_64__) || defined(_M_X64)
    constexpr unsigned flags = _MM_FLUSH_ZERO_ON | _MM_DENORMALS_ZERO_ON;
    if (flush) _mm_setcsr(_mm_getcsr() | flags);
    const unsigned active = _mm_getcsr() & flags;
    mode = active == 0 ? "gradual" : (active == flags ? "daz_ftz" : "mixed");
#else
    if (flush) {
        std::cerr << "--flush-subnormals requires x86-64\n";
        return 2;
    }
#endif
    if (precision == "float") benchmark<float>(name, precision, mode);
    else benchmark<double>(name, precision, mode);
}
