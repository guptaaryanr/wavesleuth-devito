#pragma once

#include <cstddef>
#include <functional>
#include <span>
#include <string>
#include <vector>

namespace wavesleuth {

// A square operator writes the whole output, with no aliasing of the spans.
template<class T>
using LinearMap = std::function<void(std::span<const T>, std::span<T>)>;

struct CGOptions {
    std::size_t max_iterations{100};
    double rtol{1.e-6}, atol{};
    int threads{1};
};

template<class T>
struct CGResult {
    std::vector<T> x;
    std::vector<double> residuals;  // Euclidean norms from the initial guess through the last update
    double true_residual{};         // independently recomputed norm of b - A x
    std::string status;             // converged, iteration_limit, stagnation or breakdown
    std::size_t applications{};     // includes explicit residual checks
    std::size_t restarts{};         // failed convergence checks
};

// Optional diagnostic, called after each update with x, r and the direction used.
template<class T>
using CGObserver = std::function<void(std::span<const T>, std::span<const T>, std::span<const T>)>;

// Start at zero. Both the operator and optional inverse preconditioner must
// be fixed, symmetric and positive definite. Explicit float and double builds.
template<class T>
CGResult<T> conjugate_gradient(const LinearMap<T>& apply, std::span<const T> rhs,
                               CGOptions options, const LinearMap<T>& inverse = {},
                               const CGObserver<T>& observe = {});

template<class T>
double dot(std::span<const T> x, std::span<const T> y, int threads = 1);

template<class T>
double norm(std::span<const T> x, int threads = 1);

}  // namespace wavesleuth
