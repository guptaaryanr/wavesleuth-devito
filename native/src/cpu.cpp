#include <wavesleuth/acoustic.hpp>

#include <cmath>
#include <stdexcept>
#include <utility>

#ifdef _OPENMP
#include <cfenv>
#include <omp.h>
#endif

namespace wavesleuth {
namespace {

// The centre is always valid. Only a scalar boundary strip needs ghost values.
template<int Order, bool Interior, class T>
inline T difference(const T* p, std::size_t i, std::size_t count,
                    std::size_t stride, bool wall) noexcept {
    const T left = (Interior || i > 0) ? *(p - stride) : 0;
    const T right = (Interior || i + 1 < count) ? *(p + stride) : 0;
    const T near = (left - *p) + (right - *p);
    if constexpr (Order == 2) {
        return near;
    } else {
        const T ghost = wall ? -*p : 0;
        const T far_left = (Interior || i >= 2) ? *(p - 2 * stride) : ghost;
        const T far_right = (Interior || i + 2 < count) ? *(p + 2 * stride) : ghost;
        const T far = (far_left - *p) + (far_right - *p);
        return (16 * near - far) / 12;
    }
}

template<class T>
struct Update {
    std::size_t nx, nz;
    const T *mass, *damping;
    T ix2, iz2, k2, k;
    bool wall;

    template<int Order, bool Interior>
    int segment(std::size_t x, std::size_t begin, std::size_t end,
                const T* current, T* __restrict previous) const noexcept {
        int bad = 0;
#if defined(_OPENMP)
        #pragma omp simd reduction(|:bad)
#endif
        for (std::size_t z = begin; z < end; ++z) {
            const auto i = x * nz + z;
            const T* u = current + i;
            const T laplace = ix2 * difference<Order, Interior>(u, x, nx, nz, wall)
                            + iz2 * difference<Order, Interior>(u, z, nz, 1, wall);
            const T increment = mass[i] * (*u - previous[i]) + k2 * laplace;
            // Only the same-index old value is needed. Reuse its cache line.
            const T value = *u + increment / (mass[i] + k * damping[i]);
            previous[i] = value;
            bad |= !std::isfinite(value);
        }
        return bad;
    }

    template<int Order>
    int row(std::size_t x, const T* current, T* previous) const noexcept {
        constexpr std::size_t radius = Order / 2;
        const std::size_t edge = wall ? 1 : 0;
        if (x < radius || x >= nx - radius)
            return segment<Order, false>(x, edge, nz - edge, current, previous);
        int bad = segment<Order, false>(x, edge, radius, current, previous);
        bad |= segment<Order, true>(x, radius, nz - radius, current, previous);
        bad |= segment<Order, false>(x, nz - radius, nz - edge, current, previous);
        return bad;
    }
};
}  // namespace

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
    const Update<T> update{nx, nz, s.mass_.data(), s.damping_.data(),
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
