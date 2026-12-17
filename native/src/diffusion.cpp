#include <wavesleuth/diffusion.hpp>
#include "parallel.hpp"
#ifdef WAVESLEUTH_CUDA
#include "diffusion_cuda.hpp"
#endif

#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavesleuth {
namespace {
using std::size_t;

template<class T>
void check_coefficients(T shift, T scale) {
    if (!(std::isfinite(shift) && shift >= 0 && std::isfinite(scale) && scale >= 0))
        throw std::invalid_argument("Expected finite nonnegative shift and scale");
}

template<class T>
void check_buffers(size_t n, std::span<const T> x, std::span<T> y) {
    const std::less<const T*> before;
    if (x.size() != n || y.size() != n ||
        (before(x.data(), y.data()+n) && before(y.data(), x.data()+n)))
        throw std::invalid_argument("Expected disjoint input and output on the cell grid");
}

template<class F>
void rows(size_t n, int threads, F compute) {
    if (threads < 1) throw std::invalid_argument("Expected a positive thread count");
    int bad = 0;
#ifdef _OPENMP
    const int team = detail::vector_threads(n, threads);
    #pragma omp parallel for schedule(static) num_threads(team) reduction(|:bad) if(team > 1)
#else
    if (threads > 1) throw std::invalid_argument("Rebuild with WAVESLEUTH_ENABLE_OPENMP=ON");
#endif
    for (size_t i = 0; i < n; ++i) bad |= !std::isfinite(compute(i));
    if (bad) throw std::overflow_error("Nonfinite diffusion result");
}

// Avoid overflow in the product of the two diffusivities.
template<class T>
T face(T a, T b, double h) {
    if (a == 0 || b == 0) return 0;
    const double lo = std::min(a, b), hi = std::max(a, b);
    const T w = T((lo * (2/(1+lo/hi)) / h) / h);
    if (!std::isnormal(w)) throw std::invalid_argument("Unrepresentable face conductance");
    return w;
}
}  // namespace

template<class T>
Diffusion<T>::Diffusion(Shape2D shape, double dx, double dz, std::span<const T> d)
    : shape_(shape) {
    const auto n = shape.size(), nz = shape.nz;
    if (d.size() != n || !(dx > 0 && dz > 0 && std::isfinite(dx) && std::isfinite(dz)) ||
        !std::all_of(d.begin(), d.end(), [](T v) { return v >= 0 && std::isfinite(v); }))
        throw std::invalid_argument("Expected positive cell widths and finite nonnegative diffusivity");
    wx_.resize(n);
    wz_.resize(n);
    for (size_t i = 0; i < n; ++i) {
        if (i < n-nz) wx_[i] = face(d[i], d[i+nz], dx);
        if (i%nz != nz-1) wz_[i] = face(d[i], d[i+1], dz);
        max_degree_ = std::max(max_degree_, degree(i));
    }
    if (!std::isfinite(max_degree_)) throw std::invalid_argument("Unrepresentable diffusion diagonal");
}

template<class T>
template<class F>
void Diffusion<T>::neighbours(size_t i, F visit) const {
    const auto nz = shape_.nz;
    if (i >= nz) visit(i-nz, wx_[i-nz]);
    if (i%nz) visit(i-1, wz_[i-1]);
    if (i%nz != nz-1) visit(i+1, wz_[i]);
    if (i < wx_.size()-nz) visit(i+nz, wx_[i]);
}

template<class T>
T Diffusion<T>::degree(size_t i) const {
    if (i >= wx_.size()) throw std::out_of_range("Cell index outside diffusion grid");
    T sum{};
    neighbours(i, [&](size_t, T w) { sum += w; });
    return sum;
}

template<class T>
void Diffusion<T>::apply(std::span<const T> x, std::span<T> y, T shift, T scale, int threads) const {
    const auto n = shape_.size();
    check_buffers(n, x, y);
    if (wx_.size() != n) throw std::logic_error("Moved-from diffusion operator");
    check_coefficients(shift, scale);
    if (scale == 0) {
        rows(n, threads, [&](size_t i) { return y[i] = shift*x[i]; });
        return;
    }
    // Parallelise whole x rows. Resolve the z endpoints separately so
    // the hot loop has unit stride and no per-cell remainder operations.
    const auto [nx, nz] = shape_;
    const auto* u = x.data();
    auto* __restrict v = y.data();
    const auto* wx = wx_.data();
    const auto* wz = wz_.data();
    // Scale the conductance first. The unscaled flux can overflow or
    // underflow even when the implicit system is well conditioned.
    auto flux = [scale](T w, T a, T b) { return w == 0 ? T{} : (scale*w)*(a-b); };
    auto endpoint = [&](size_t i) {
        T sum{};
        neighbours(i, [&](size_t j, T w) { sum += flux(w, u[i], u[j]); });
        v[i] = shift*u[i] + sum;
        return !std::isfinite(v[i]);
    };
    int bad = 0;
    [[maybe_unused]] const int team = detail::vector_threads(n, threads);
#ifndef _OPENMP
    if (threads > 1) throw std::invalid_argument("Rebuild with WAVESLEUTH_ENABLE_OPENMP=ON");
#else
    #pragma omp parallel for schedule(static) num_threads(team) reduction(|:bad) if(team > 1)
#endif
    for (size_t row = 0; row < nx; ++row) {
        const auto begin = row*nz;
        bad |= endpoint(begin);
        if (nz > 1) bad |= endpoint(begin+nz-1);
#ifdef _OPENMP
        #pragma omp simd reduction(|:bad)
#endif
        for (size_t i = begin+1; i < begin+nz-1; ++i) {
            T sum = row ? flux(wx[i-nz], u[i], u[i-nz]) : T{};
            sum += flux(wz[i-1], u[i], u[i-1]);
            sum += flux(wz[i], u[i], u[i+1]);
            if (row+1 < nx) sum += flux(wx[i], u[i], u[i+nz]);
            v[i] = shift*u[i] + sum;
            bad |= !std::isfinite(v[i]);
        }
    }
    if (bad) throw std::overflow_error("Nonfinite diffusion result");
}

template<class T>
SparseDiffusion<T> Diffusion<T>::assemble(T shift, T scale) const {
    check_coefficients(shift, scale);
    SparseDiffusion<T> a(shape_);
    const auto n = shape_.size();
    if (wx_.size() != n) throw std::logic_error("Moved-from diffusion operator");
    a.offsets_.reserve(n+1);
    a.offsets_.push_back(0);
    for (size_t i = 0; i < n; ++i) {
        auto append = [&](size_t col, T value) {
            if (!std::isfinite(value)) throw std::overflow_error("Nonfinite sparse coefficient");
            if (value != 0) {
                a.columns_.push_back(col);
                a.values_.push_back(value);
            }
        };
        neighbours(i, [&](size_t j, T w) { if (j < i) append(j, -scale*w); });
        append(i, shift + scale*degree(i));
        neighbours(i, [&](size_t j, T w) { if (j > i) append(j, -scale*w); });
        a.offsets_.push_back(a.values_.size());
    }
    return a;
}

template<class T>
void SparseDiffusion<T>::apply(std::span<const T> x, std::span<T> y, int threads) const {
    const auto n = shape_.size();
    if (offsets_.size() != n+1) throw std::logic_error("Moved-from sparse operator");
    check_buffers(n, x, y);
    rows(n, threads, [&](size_t i) {
        T sum{};
        for (size_t k = offsets_[i]; k < offsets_[i+1]; ++k) sum += values_[k] * x[columns_[k]];
        return y[i] = sum;
    });
}

template<class T>
CGResult<T> Diffusion<T>::solve(std::span<const T> rhs, T tau, CGOptions options,
                                Execution path, bool fused) const {
    check_coefficients(T{1}, tau);
    const auto n = shape_.size();
    if (wx_.size() != n) throw std::logic_error("Moved-from diffusion operator");
    if (rhs.size() != n || !std::all_of(rhs.begin(), rhs.end(), [](T x) { return std::isfinite(x); }) ||
        options.threads < 1 || !std::isfinite(options.rtol) || options.rtol < 0 ||
        !std::isfinite(options.atol) || options.atol < 0)
        throw std::invalid_argument("Invalid implicit solve controls or right hand side");
    if (!std::isfinite(1 + tau*max_degree_)) throw std::invalid_argument("Unrepresentable implicit diagonal");
    if (path == Execution::cuda) {
#ifdef WAVESLEUTH_CUDA
        return detail::cuda_diffuse<T>(shape_, wx_, wz_, tau, rhs, options, fused);
#else
        throw std::invalid_argument("Rebuild with WAVESLEUTH_ENABLE_CUDA=ON");
#endif
    }
    if (path != Execution::reference && path != Execution::openmp)
        throw std::invalid_argument("Unsupported diffusion execution mode");
#ifndef _OPENMP
    if (path == Execution::openmp) throw std::invalid_argument("Rebuild with WAVESLEUTH_ENABLE_OPENMP=ON");
#endif
    if (!fused) throw std::invalid_argument("The fusion control is specific to CUDA");
    options.threads = path == Execution::reference ? 1 : detail::vector_threads(n, options.threads);
    std::vector<T> inverse(n);
    rows(n, options.threads, [&](size_t i) { return inverse[i] = 1 / (1 + tau*degree(i)); });
    LinearMap<T> op = [&](auto x, auto y) { apply(x, y, T{1}, tau, options.threads); };
    LinearMap<T> jacobi = [&](auto x, auto y) {
        rows(n, options.threads, [&](size_t i) { return y[i] = x[i]*inverse[i]; });
    };
    return conjugate_gradient<T>(op, rhs, options, jacobi);
}

template class Diffusion<float>;
template class Diffusion<double>;
template class SparseDiffusion<float>;
template class SparseDiffusion<double>;

}  // namespace wavesleuth
