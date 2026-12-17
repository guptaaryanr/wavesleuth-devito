#include <wavesleuth/acoustic.hpp>

#ifdef _OPENMP
#include <cfenv>
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace wavesleuth;

struct Errors {
    double l2{}, peak{};
    int comparisons{};
};

// Regression budgets and their rationale are in docs/phase2/verification.md.
template<class T>
void compare(const ForwardResult<T>& reference, const ForwardResult<T>& result,
             std::size_t nt, Errors& worst) {
    const double budget = 4 * std::max<std::size_t>(16, nt - 2) * std::numeric_limits<T>::epsilon();
    auto check = [&](const auto& a, const auto& b, const char* name) {
        if (a.size() != b.size()) throw std::runtime_error(std::string(name) + " shape mismatch");
        double sum = 0, peak = 0, error_sum = 0, error_peak = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const double u = a[i], diff = b[i] - u;
            if (!std::isfinite(u) || !std::isfinite(diff)) {
                throw std::runtime_error(std::string(name) + " nonfinite value");
            }
            sum += u * u;
            peak = std::max(peak, std::abs(u));
            error_sum += diff * diff;
            error_peak = std::max(error_peak, std::abs(diff));
        }
        if (error_sum > budget * budget * sum || error_peak > 2 * budget * peak) {
            std::cerr << name << " error norm=" << std::sqrt(error_sum)
                      << " reference norm=" << std::sqrt(sum)
                      << " error peak=" << error_peak << " reference peak=" << peak << '\n';
            throw std::runtime_error("CPU result exceeds reference tolerance");
        }
        if (sum > 0) worst.l2 = std::max(worst.l2, std::sqrt(error_sum / sum));
        if (peak > 0) worst.peak = std::max(worst.peak, error_peak / peak);
    };
    check(reference.traces, result.traces, "traces");
    check(reference.final_wavefield, result.final_wavefield, "final wavefield");
    check(reference.snapshots, result.snapshots, "snapshots");
    ++worst.comparisons;
}

template<class T>
void identical(const ForwardResult<T>& a, const ForwardResult<T>& b, const char* message) {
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

template<class T>
void check_reuse(ForwardSolver<T>& solver, const std::vector<T>& model,
                 const ForwardResult<T>& first) {
    ForwardResult<T> result;
    std::vector<T> other(model.size(), T{0.75});
    solver.run(other, result);
    if (result.traces == first.traces) throw std::runtime_error("Unchanged traces for new model");
    expect_error<std::invalid_argument>([&] { solver.run({}, result); });
    for (const T invalid : {T{0}, std::numeric_limits<T>::quiet_NaN(), T{100}}) {
        other.back() = invalid;
        expect_error<std::invalid_argument>([&] { solver.run(other, result); });
    }
    // The full model must be consumed before its storage is used for the final plane.
    result.final_wavefield = model;
    solver.run(result.final_wavefield, result);
    identical(first, result, "Aliased input or stale state after model change");
    result.traces = model;
    solver.run(result.traces, result);
    identical(first, result, "Model overwritten during trace buffer resizing");
    solver.run(model, result, false);
    if (!result.traces.empty()) throw std::runtime_error("Sampling disabled but traces retained");
    result.traces = first.traces;
    identical(first, result, "Disabling sampling changed saved fields");
    solver.run(model, result);
    identical(first, result, "Repeated invocation was nondeterministic");
}

struct Trial {
    Shape2D shape;
    std::size_t nt;
    ShotMode mode;
    bool save;
    bool near_limit{false};
};

ForwardConfig configuration(Trial trial, int order, Boundary boundary) {
    constexpr double dx = 1.0 / 32, dz = 1.0 / 24;
    const auto [nx, nz] = trial.shape;
    const double lx = (nx - 1) * dx, lz = (nz - 1) * dz;
    const double limit = order == 2 ? 1 : std::sqrt(0.75);
    const double dt = trial.near_limit ? 0.99 * limit / (1.5 * std::hypot(1 / dx, 1 / dz)) : 1.0 / 128;
    const Scheme scheme{{trial.shape, lx, lz}, dt, order, boundary, 9, 25};
    const Point a{1.25 * dx, 1.75 * dz}, b{lx - 0.5 * dx, lz - 0.25 * dz};
    Acquisition acquisition{{a, a, {lx, lz}, b, {1.5 * dx, 1.25 * dz}},
                            {{0, 0}, a, b, {lx, lz}, a, {lx * 0.5, lz * 0.5}}, trial.mode};
    return {scheme, trial.nt, trial.nt == 3 ? 1.5 / dt : 18, acquisition, trial.save};
}

#ifdef _OPENMP
#if defined(FE_DOWNWARD)
// Another library can leave a pooled worker in a different rounding mode.
template<class T>
void check_rounding(ForwardSolver<T>& solver, const std::vector<T>& velocity,
                    const ForwardResult<T>& expected) {
    const int caller = std::fegetround();
    int error = 0;
    #pragma omp parallel reduction(|:error)
    {
        if (omp_get_thread_num() != 0) error |= std::fesetround(FE_DOWNWARD);
    }
    ForwardResult<T> actual;
    solver.run(velocity, actual);
    if (std::fegetround() != caller) throw std::runtime_error("Caller rounding mode changed");
    #pragma omp parallel reduction(|:error)
    {
        if (omp_get_thread_num() != 0) error |= std::fesetround(caller);
    }
    if (error) throw std::runtime_error("Cannot configure worker rounding mode");
    identical(expected, actual, "Pooled worker rounding mode changed result");
}
#endif

template<class T>
void check_nested(const ForwardConfig& cfg, const std::vector<T>& velocity) {
    const std::array models{velocity, std::vector<T>(velocity.size(), T{1})};
    std::array<ForwardResult<T>, 2> expected, actual;
    std::array<std::exception_ptr, 2> failures{};
    omp_set_num_threads(1);
    ForwardSolver<T> baseline(cfg, Execution::openmp);
    for (int i = 0; i < 2; ++i) baseline.run(models[i], expected[i]);

    omp_set_num_threads(4);
    #pragma omp parallel for num_threads(2) schedule(static, 1)
    for (int i = 0; i < 2; ++i) {
        try {
            ForwardSolver<T> inner(cfg, Execution::openmp);
            inner.run(models[i], actual[i]);
        } catch (...) {
            failures[i] = std::current_exception();
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (failures[i]) std::rethrow_exception(failures[i]);
        identical(expected[i], actual[i], "Nested OpenMP invocation changed result");
    }
}
#endif

template<class T>
void exercise(Trial trial, int order, Boundary boundary, Errors& worst) {
    const auto cfg = configuration(trial, order, boundary);
    std::vector<T> model(trial.shape.size(), T{1.5});
    if (!trial.near_limit) {
        for (std::size_t i = 0; i < model.size(); ++i) {
            if ((i / trial.shape.nz + 3 * (i % trial.shape.nz)) % 7 < 3) model[i] = T{2};
        }
    }
    const auto original = model;
    ForwardResult<T> reference, serial;
    ForwardSolver<T>(cfg, Execution::reference).run(model, reference);
    ForwardSolver<T> optimized(cfg, Execution::optimized);
    optimized.run(model, serial);
    compare(reference, serial, trial.nt, worst);
    const bool reuse = trial.shape.nx == 35;  // Replay the odd rectangular case.
    if (reuse) check_reuse(optimized, model, serial);
#ifdef _OPENMP
    omp_set_num_threads(1);
#if _OPENMP >= 200805
    omp_set_schedule(omp_sched_static, 0);
#endif
    ForwardSolver<T> parallel(cfg, Execution::openmp);
    ForwardResult<T> single, team;
    parallel.run(model, single);
    compare(reference, single, trial.nt, worst);
    for (int workers : {2, 4, 6}) {
        if (workers == 6 && trial.shape.nx != 5) continue;
        omp_set_num_threads(workers);
#if _OPENMP >= 200805
        omp_set_schedule(workers == 2 ? omp_sched_dynamic : omp_sched_static, 1);
#endif
        parallel.run(model, team);
        identical(single, team, "OpenMP worker count or schedule changed result");
    }
    if (reuse) {
        check_reuse(parallel, model, single);
#if defined(FE_DOWNWARD)
        check_rounding(parallel, model, single);
#endif
        if (boundary == Boundary::sponge) check_nested(cfg, model);
    }
#endif
    if (model != original) throw std::runtime_error("Solver modified borrowed velocity");
}

// Both failures are below the CFL limit. The only receiver is far from the overflow.
template<class T>
void check_overflow(Execution execution) {
    const double dt = std::sqrt(static_cast<double>(std::numeric_limits<T>::max())) / 16;
    const Scheme scheme{{{9, 9}, 48 * dt, 48 * dt}, dt, 2};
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

template<class T>
void suite() {
    using enum ShotMode;
    const Trial trials[] = {
        {{5, 5}, 3, simultaneous, true},
        {{5, 23}, 27, sequential, true},
        {{19, 5}, 41, simultaneous, true},
        {{32, 32}, 60, sequential, false},
        {{35, 43}, 79, simultaneous, true},
        {{67, 65}, 31, simultaneous, false},
        {{19, 19}, 241, simultaneous, true, true},
    };
    Errors worst;
    for (int order : {2, 4}) {
        for (auto boundary : {Boundary::zero_exterior, Boundary::dirichlet, Boundary::sponge}) {
            for (auto trial : trials) {
                try {
                    exercise<T>(trial, order, boundary, worst);
                } catch (...) {
                    std::cerr << "precision=" << sizeof(T) * 8 << " order=" << order
                              << " boundary=" << static_cast<int>(boundary)
                              << " grid=" << trial.shape.nx << 'x' << trial.shape.nz << '\n';
                    throw;
                }
            }
        }
    }
    check_overflow<T>(Execution::reference);
    check_overflow<T>(Execution::optimized);
#ifdef _OPENMP
    omp_set_num_threads(4);
    check_overflow<T>(Execution::openmp);
#else
    const auto cfg = configuration(trials[0], 2, Boundary::zero_exterior);
    expect_error<std::invalid_argument>([&] { ForwardSolver<T> missing(cfg, Execution::openmp); });
#endif
    std::cout << "precision=" << sizeof(T) * 8 << " comparisons=" << worst.comparisons
              << " worst_relative_L2=" << worst.l2 << " worst_relative_peak=" << worst.peak << '\n';
}
}  // namespace

int main() {
    try {
#ifdef _OPENMP
        omp_set_dynamic(0);
#if _OPENMP >= 200805
        omp_set_max_active_levels(1);
#else
        omp_set_nested(0);
#endif
        std::cout << "OpenMP team sizes";
        for (int workers : {1, 2, 4, 6}) {
            omp_set_num_threads(workers);
            #pragma omp parallel
            {
                #pragma omp single
                { std::cout << ' ' << omp_get_num_threads(); }
            }
        }
        std::cout << '\n';
#endif
        suite<float>();
        suite<double>();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
