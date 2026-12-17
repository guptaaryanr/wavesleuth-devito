// Whole forward runs, including material validation, reset and acquisition.
// Launch one process per configuration. Keep every sample for later analysis.
#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace wavesleuth;
using Clock = std::chrono::steady_clock;

template<class T>
void measure(std::string_view method, int n, int steps, int repeats) {
    const auto side = static_cast<std::size_t>(n);
    const auto nt = static_cast<std::size_t>(steps) + 2;
    const double mid = n / 2;
    const Scheme scheme{{{side, side}, n - 1., n - 1.}, 0.25, 4, Boundary::sponge, 6, 8};
    Acquisition survey{{{mid + .25, mid - .5}}, {}};
    for (int r = 0; r < 10; ++r) survey.receivers.push_back({mid + 1.25, mid + r - 4.5});
    const ForwardConfig cfg{scheme, nt, .1875, survey};
    std::vector<T> velocity(side * side, T{1.5});
    std::fill(velocity.begin() + (side / 2 + 3) * side, velocity.end(), T{2});

    std::cout << "method,bits,n,steps,threads,repeat,elapsed_ms,trace_l2\n";
    if (method == "prepare") {
        WaveStepper<T> workspace(scheme);
        workspace.set_velocity(velocity);
        for (int i = 0; i < repeats; ++i) {
            const auto t0 = Clock::now();
            workspace.set_velocity(velocity);
            const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
            std::cout << std::setprecision(17) << method << ',' << 8 * sizeof(T) << ',' << n
                      << ',' << steps << ",1," << i << ',' << elapsed_ms << ",\n";
        }
        return;
    }
    Execution mode = Execution::reference;
    int threads = 1;
    if (method == "optimized" || method == "workspace") mode = Execution::optimized;
    else if (method == "openmp") {
        mode = Execution::openmp;
#ifdef _OPENMP
        #pragma omp parallel
        {
            #pragma omp master
            threads = omp_get_num_threads();
        }
        if (omp_get_dynamic() || threads != omp_get_max_threads())
            throw std::runtime_error("Require a fixed-size OpenMP team");
#endif
    } else if (method != "reference") throw std::invalid_argument("Unknown method");
    ForwardSolver<T> solver(cfg, mode);
    ForwardResult<T> result;
    solver.run(velocity, result);
    const auto baseline = result.traces;
    double norm = 0;
    for (double sample : baseline) norm += sample * sample;
    if (!(norm > 0 && std::isfinite(norm))) throw std::runtime_error("Invalid trace");
    auto sample = [&](int i, bool rebuild) {
        auto t0 = Clock::now();
        if (rebuild) ForwardSolver<T>(cfg, mode).run(velocity, result);
        else solver.run(velocity, result);
        const double elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
        if (result.traces != baseline) throw std::runtime_error("Trace changed on replay");
        const auto label = rebuild ? "rebuild" : method;
        std::cout << std::setprecision(17) << label << ',' << 8 * sizeof(T) << ',' << n << ','
                  << steps << ',' << threads << ',' << i << ',' << elapsed_ms << ',' << std::sqrt(norm) << '\n';
    };
    for (int i = 0; i < repeats; ++i) {
        // One extra measurement per pair, retaining the caller's trace buffer
        // and changing only the lifetime of the internal solver workspace.
        if (method == "workspace" && i % 2 == 0) sample(i, true);
        sample(i, false);
        if (method == "workspace" && i % 2 != 0) sample(i, true);
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6) throw std::invalid_argument("Usage: wavesleuth_cpu_bench method bits n steps repeats");
        const auto bits = std::stoi(argv[2]), n = std::stoi(argv[3]);
        const auto steps = std::stoi(argv[4]), repeats = std::stoi(argv[5]);
        if (n < 16 || steps < 2 || repeats < 1 || (bits != 32 && bits != 64))
            throw std::invalid_argument("Invalid measurement configuration");
        if (bits == 32) measure<float>(argv[1], n, steps, repeats);
        else measure<double>(argv[1], n, steps, repeats);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
