#include <wavesleuth/acoustic.hpp>
#include "stencil.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <cfenv>
#include <omp.h>
#endif

namespace wavesleuth {

template<class T>
void ForwardSolver<T>::cpu_shot(std::size_t shot, ForwardResult<T>& result) {
    if (config_.scheme.space_order == 2) propagate_shot<2>(shot, result);
    else propagate_shot<4>(shot, result);
}

template<class T>
template<int Order>
void ForwardSolver<T>::propagate_shot(std::size_t shot, ForwardResult<T>& result) {
    auto& s = stepper_;
    const auto nx = s.scheme_.grid.shape.nx, nz = s.scheme_.grid.shape.nz;
    const bool wall = s.scheme_.boundary == Boundary::dirichlet;
    const std::size_t first = wall ? 1 : 0, last = nx - first;
    const detail::Update<T> update{nx, nz, s.mass_.data(), s.damping_.data(),
                           s.inv_dx2_, s.inv_dz2_, s.dt2_, static_cast<T>(s.scheme_.dt), wall};
    T* previous = s.previous_.data();
    T* current = s.current_.data();
#ifdef _OPENMP
    if (execution_ == Execution::openmp && !omp_in_parallel()) {
        // Pool workers can retain a different rounding or underflow mode
        // after a call to another library. Use the caller's for this shot.
        std::fenv_t caller{};
        if (std::fegetenv(&caller)) throw std::runtime_error("Cannot read floating-point mode");
        int bad = 0, environment_error = 0;
        bool failed = false;
        const auto nt = config_.nt;
        const auto* solver = this;
        #pragma omp parallel default(none) firstprivate(previous, current) \
            shared(bad, failed, shot, result, update, caller, first, last, nx, nz, nt, solver) \
            reduction(|:environment_error)
        {
            std::fenv_t saved{};
            const bool worker = omp_get_thread_num() != 0;
            const bool restore = worker && std::fegetenv(&saved) == 0;
            if (worker && (!restore || std::fesetenv(&caller))) environment_error = 1;
            for (std::size_t n = 1; n < nt - 1; ++n) {
                // The row loop joins before any injection. Only an integer
                // error flag is reduced, never floating-point field data.
#ifdef WAVESLEUTH_RUNTIME_SCHEDULE
                #pragma omp for schedule(runtime) reduction(|:bad)
#else
                #pragma omp for schedule(static) reduction(|:bad)
#endif
                for (auto x = first; x < last; ++x)
                    bad |= update.template row<Order>(x, current, previous);
                #pragma omp master
                {
                    failed = bad || !solver->record(shot, n, {previous, nx * nz}, result);
                }
                // All workers must see the injected field and the same
                // stop decision before rotating their private pointers.
                #pragma omp barrier
                if (failed) break;
                std::swap(previous, current);
            }
            if (restore && std::fesetenv(&saved)) environment_error = 1;
        }
        if (environment_error) throw std::runtime_error("Cannot restore floating-point mode");
        if (failed) throw std::overflow_error("Nonfinite wavefield or acquisition");
        return;
    }
#endif
    for (std::size_t n = 1; n < config_.nt - 1; ++n) {
        int bad = 0;
        for (auto x = first; x < last; ++x)
            bad |= update.template row<Order>(x, current, previous);
        if (bad || !record(shot, n, {previous, nx * nz}, result))
            throw std::overflow_error("Nonfinite wavefield or acquisition");
        std::swap(previous, current);
    }
}

template void ForwardSolver<float>::cpu_shot(std::size_t, ForwardResult<float>&);
template void ForwardSolver<double>::cpu_shot(std::size_t, ForwardResult<double>&);
}  // namespace wavesleuth
