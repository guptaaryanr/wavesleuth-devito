#pragma once

#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

namespace wavesleuth::test {

// Scale the roundoff budget by the number of updates, with a floor for short shots.
struct Errors {
    double relative{}, peak{}, absolute{};
    std::size_t changed{};

    template<class T>
    void compare(const std::vector<T>& reference, const std::vector<T>& actual, std::size_t nt) {
        if (reference.size() != actual.size()) throw std::runtime_error("Incorrect array size");
        double sum = 0, scale = 0, err = 0, maximum = 0;
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const double u = reference[i], diff = actual[i] - u;
            if (!std::isfinite(diff)) throw std::runtime_error("Nonfinite comparison");
            sum += u * u;
            scale = std::max(scale, std::abs(u));
            err += diff * diff;
            maximum = std::max(maximum, std::abs(diff));
            changed += diff != 0;
        }
        const double bound = 4 * std::max<std::size_t>(16, nt - 2) * std::numeric_limits<T>::epsilon();
        if (sum > 0) relative = std::max(relative, std::sqrt(err / sum));
        if (scale > 0) peak = std::max(peak, maximum / scale);
        absolute = std::max(absolute, maximum);
        if (err > bound * bound * sum || maximum > 2 * bound * scale) {
            std::cerr << "error_norm=" << std::sqrt(err) << " reference_norm=" << std::sqrt(sum)
                      << " absolute_max=" << maximum << " reference_peak=" << scale << '\n';
            throw std::runtime_error("Forward comparison exceeded tolerance");
        }
    }

    void report(const char* name) const {
        std::cout << ' ' << name << " relative_L2=" << relative << " relative_peak=" << peak
                  << " max_absolute=" << absolute << " changed=" << changed << '\n';
    }
};

struct Comparisons {
    Errors traces, final, snapshots;
    int cases{};

    template<class T>
    void compare(const ForwardResult<T>& a, const ForwardResult<T>& b, std::size_t nt) {
        traces.compare(a.traces, b.traces, nt);
        final.compare(a.final_wavefield, b.final_wavefield, nt);
        snapshots.compare(a.snapshots, b.snapshots, nt);
        ++cases;
    }

    void report(const char* name) const {
        std::cout << "against=" << name << " cases=" << cases << '\n';
        traces.report("traces");
        final.report("final");
        snapshots.report("snapshots");
    }
};

template<class T>
void identical(const ForwardResult<T>& a, const ForwardResult<T>& b, const char* message = "Replay changed output bytes") {
    auto same = [](const auto& x, const auto& y) {
        return x.size() == y.size() &&
               (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0);
    };
    if (!same(a.traces, b.traces) || !same(a.final_wavefield, b.final_wavefield) ||
        !same(a.snapshots, b.snapshots)) throw std::runtime_error(message);
}

template<class Exception, class F>
void expect_error(F run) {
    try {
        run();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Expected solver error was not raised");
}

// Both failures are below the CFL limit. The only receiver is far from the overflow.
template<class T>
void check_overflow(Execution execution) {
    const double dt = std::sqrt(static_cast<double>(std::numeric_limits<T>::max())) / 16;
    const Scheme scheme{{{9, 9}, 48 * dt, 48 * dt}, dt, 2};
    // Overflow during injection or on the following update.
    for (std::size_t count : {128, 80}) {
        const std::size_t nt = count == 128 ? 3 : 4;
        Acquisition sources{std::vector<Point>(count, {24 * dt, 24 * dt}), {{0, 0}}};
        ForwardSolver<T> solver({scheme, nt, 1.5 / dt, sources, true}, execution);
        const std::vector<T> safe(81, T{0.5}), large(81, T{1.5});
        ForwardResult<T> expected, result;
        solver.run(safe, expected);
        const T centre = expected.final_wavefield.at(40);
        if (!(centre > 0 && std::isfinite(centre))) throw std::runtime_error("Invalid overflow control");
        expect_error<std::overflow_error>([&] { solver.run(large, result); });
        solver.run(safe, result);
        identical(expected, result, "Overflow corrupted the next invocation");
    }
}

}  // namespace wavesleuth::test
