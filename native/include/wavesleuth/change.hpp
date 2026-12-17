#pragma once

#include <wavesleuth/adjoint.hpp>
#include <wavesleuth/krylov.hpp>

namespace wavesleuth {

enum class Preconditioner { none, jacobi, ssor };

template<class T>
struct ChangeProblem {
    std::span<const T> mass;           // baseline squared slowness
    T smoothness{}, magnitude{};      // lambda >= 0, mu > 0
    std::span<const T> diffusivity{};  // empty for uniform unit weights
    ReverseOptions wave{};            // active cells, shot storage and thread limit
};

struct ChangeStats {
    std::size_t jvp_calls{}, vjp_calls{}, preconditioner_bytes{}, wave_workspace_bytes{};
    double jvp_seconds{}, vjp_seconds{}, setup_seconds{}, apply_seconds{};
};

template<class T>
struct ChangeResult {
    CGResult<T> solve;
    std::vector<T> predicted;  // modelled change in receiver traces
    ChangeStats stats;
};

// Borrow the trace-only survey and inputs for one call. Inactive cells
// are zero in every iterate. The matrix is SPD on the active subspace.
template<class T>
struct ChangeOperator {
    static std::vector<T> normal(ForwardSolver<T>& solver, const ChangeProblem<T>& problem,
                                 std::span<const T> direction);
    static ChangeResult<T> solve(ForwardSolver<T>& solver, const ChangeProblem<T>& problem,
                                 std::span<const T> data, CGOptions options,
                                 Preconditioner preconditioner = Preconditioner::none);
};

extern template struct ChangeOperator<float>;
extern template struct ChangeOperator<double>;

}  // namespace wavesleuth
