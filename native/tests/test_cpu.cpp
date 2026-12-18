#include "forward_checks.hpp"

#ifdef _OPENMP
#include <cfenv>
#include <omp.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace wavesleuth;
using namespace wavesleuth::test;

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
void exercise(Trial trial, int order, Boundary boundary, Comparisons& worst) {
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
    worst.compare(reference, serial, trial.nt);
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
    worst.compare(reference, single, trial.nt);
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
    Comparisons worst;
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
    std::cout << "precision=" << sizeof(T) * 8 << '\n';
    worst.report("reference");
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
