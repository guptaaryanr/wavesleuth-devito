#include "parallel.hpp"
#include <wavesleuth/krylov.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavesleuth {
namespace {
using std::size_t;

using detail::block_size;
using detail::blocks;

// Fixed block boundaries and ordered final accumulation make reduction
// order independent of the number of workers. Reuse storage across steps.
template<class T>
struct Products {
    int threads;
    std::vector<double> sums;

    Products(size_t n, int limit) : threads(detail::vector_threads(n, limit)), sums(blocks(n)) {}

    double dot(std::span<const T> x, std::span<const T> y) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) if(threads > 1) num_threads(threads)
#endif
        for (size_t b = 0; b < sums.size(); ++b) {
            const size_t begin = b*block_size;
            const size_t end = std::min(begin+block_size, x.size());
            double sum = 0;
#ifdef _OPENMP
            #pragma omp simd reduction(+:sum)
#endif
            for (size_t i = begin; i < end; ++i) sum += double(x[i])*double(y[i]);
            sums[b] = sum;
        }
        double total = 0;
        for (double sum : sums) total += sum;
        return total;
    }

    double norm(std::span<const T> x) {
        const double squared = dot(x, x);
        if (std::isnormal(squared)) return std::sqrt(squared);
        // Protect the stopping test when squaring would underflow or overflow.
        double scale = 0;
        for (double v : x) {
            if (!std::isfinite(v)) return std::abs(v);
            scale = std::max(scale, std::abs(v));
        }
        if (!scale) return 0;
        double sum = 0;
        for (double v : x) sum += (v/scale)*(v/scale);
        return scale * std::sqrt(sum);
    }
};

bool positive(double x) {
    return std::isfinite(x) && x > 0;
}

}  // namespace

template<class T>
double dot(std::span<const T> x, std::span<const T> y, int threads) {
    if (x.size() != y.size()) throw std::invalid_argument("Mismatched vector lengths");
    return Products<T>(x.size(), threads).dot(x, y);
}

template<class T>
double norm(std::span<const T> x, int threads) {
    return Products<T>(x.size(), threads).norm(x);
}

template<class T>
CGResult<T> conjugate_gradient(const LinearMap<T>& apply, std::span<const T> rhs,
                               CGOptions options, const LinearMap<T>& inverse,
                               const CGObserver<T>& observe) {
    const size_t n = rhs.size();
    if (!apply || !n) throw std::invalid_argument("CG requires an operator and a nonempty right hand side");
    if (!std::isfinite(options.rtol) || !std::isfinite(options.atol) || options.rtol < 0 || options.atol < 0)
        throw std::invalid_argument("Expected finite nonnegative CG tolerances");
    Products<T> products(n, options.threads);
    [[maybe_unused]] const int threads = products.threads;
    CGResult<T> result;
    result.x.resize(n);
    const double initial = products.norm(rhs);
    if (!std::isfinite(initial)) throw std::invalid_argument("Nonfinite right hand side norm");
    result.true_residual = initial;
    result.residuals.push_back(initial);
    const double target = std::max(options.atol, options.rtol*initial);
    if (initial <= target || !options.max_iterations) {
        result.status = initial <= target ? "converged" : "iteration_limit";
        return result;
    }

    std::vector<T> r(rhs.begin(), rhs.end()), p(n), z(n), ap(n);
    auto check = [&] {
        apply(result.x, ap);
        ++result.applications;
#ifdef _OPENMP
        #pragma omp parallel for simd schedule(static) if(threads > 1) num_threads(threads)
#endif
        for (size_t i = 0; i < n; ++i) ap[i] = rhs[i]-ap[i];
        result.true_residual = products.norm(ap);
    };

    double previous = 0;
    result.status = "breakdown";
    for (size_t k = 0; k < options.max_iterations; ++k) {
        if (inverse) inverse(r, z);
        const auto& direction = inverse ? z : r;
        const double rho = products.dot(r, direction);
        if (!positive(rho)) break;
        const double beta = previous ? rho/previous : 0;
        if (!std::isfinite(beta)) break;
        int bad = 0;
#ifdef _OPENMP
        #pragma omp parallel for simd schedule(static) if(threads > 1) num_threads(threads) reduction(|:bad)
#endif
        for (size_t i = 0; i < n; ++i) {
            p[i] = T(direction[i] + beta*p[i]);
            bad |= !std::isfinite(p[i]);
        }
        if (bad) break;
        apply(p, ap);
        ++result.applications;
        const double curvature = products.dot(p, ap);
        if (!positive(curvature)) break;
        const double alpha = rho/curvature;
        if (!positive(alpha)) break;

        // z and Ap are dead after these updates. Stage the trial iterate
        // and residual in their storage so a failed step leaves x intact.
        int changed = 0;
#ifdef _OPENMP
        #pragma omp parallel for simd schedule(static) if(threads > 1) num_threads(threads) reduction(|:bad,changed)
#endif
        for (size_t i = 0; i < n; ++i) {
            z[i] = T(result.x[i] + alpha*p[i]);
            ap[i] = T(r[i] - alpha*ap[i]);
            bad |= !std::isfinite(z[i]) || !std::isfinite(ap[i]);
            changed |= z[i] != result.x[i];
        }
        if (bad) break;
        result.x.swap(z);
        r.swap(ap);
        const double residual = products.norm(r);
        result.residuals.push_back(residual);
        if (observe) observe(result.x, r, p);
        if (!std::isfinite(residual)) break;
        previous = rho;
        if (residual <= target || !changed || k+1 == options.max_iterations) {
            check();
            if (!std::isfinite(result.true_residual)) return result;
            if (result.true_residual <= target) result.status = "converged";
            else if (!changed) result.status = "stagnation";
            else if (k+1 == options.max_iterations) result.status = "iteration_limit";
            else {
                // A recursive residual below tolerance can be misleading.
                r.swap(ap);
                previous = 0;
                ++result.restarts;
                continue;
            }
            return result;
        }
    }
    if (result.residuals.size() > 1) check();
    return result;
}

template double dot<float>(std::span<const float>, std::span<const float>, int);
template double dot<double>(std::span<const double>, std::span<const double>, int);
template double norm<float>(std::span<const float>, int);
template double norm<double>(std::span<const double>, int);
template CGResult<float> conjugate_gradient<float>(const LinearMap<float>&, std::span<const float>,
    CGOptions, const LinearMap<float>&, const CGObserver<float>&);
template CGResult<double> conjugate_gradient<double>(const LinearMap<double>&, std::span<const double>,
    CGOptions, const LinearMap<double>&, const CGObserver<double>&);

}  // namespace wavesleuth
