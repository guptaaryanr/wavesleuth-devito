#include <wavesleuth/change.hpp>
#include <wavesleuth/diffusion.hpp>
#include "parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace wavesleuth {
namespace {
using std::size_t;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

template<class T>
Diffusion<T> prior(const Grid2D& grid, const ChangeProblem<T>& p) {
    const auto [nx, nz] = grid.shape;
    const auto n = grid.shape.size();
    const auto mask = p.wave.active;
    if (p.mass.size() != n || !(std::isfinite(p.smoothness) && p.smoothness >= 0 &&
                                std::isfinite(p.magnitude) && p.magnitude > 0))
        throw std::invalid_argument("Expected one baseline, nonnegative smoothness and positive magnitude");
    if (!mask.empty() && (mask.size() != n || *std::max_element(mask.begin(), mask.end()) != 1))
        throw std::invalid_argument("Expected a Boolean mask with at least one active cell");
    const double dx = grid.extent_x/(nx-1), dz = grid.extent_z/(nz-1);
    if (p.diffusivity.empty()) return {grid.shape, dx, dz, std::vector<T>(n, T{1})};
    return {grid.shape, dx, dz, p.diffusivity};
}

// Operate in full-sized arrays with exact zeros off the active subspace.
// The Krylov initial guess, b, H and both inverse maps preserve this invariant.
template<class T>
struct System {
    ForwardSolver<T>& solver;
    const ChangeProblem<T>& problem;
    ChangeStats& stats;
    Diffusion<T> diffusion;
    std::vector<T> inv_diagonal;

    System(ForwardSolver<T>& s, const ChangeProblem<T>& p, ChangeStats& stats)
        : solver(s), problem(p), stats(stats), diffusion(prior(s.config().scheme.grid, p)) {}

    bool active(size_t i) const {
        return problem.wave.active.empty() || problem.wave.active[i];
    }

    std::vector<T> forward(std::span<const T> x) {
        ReverseOptions options;
        options.threads = problem.wave.threads;
        options.memory_bytes = problem.wave.memory_bytes;
        const auto start = Clock::now();
        auto result = FieldOperator<T>::run(solver, {FieldAction::jvp, problem.mass, x, {}, options});
        stats.jvp_seconds += elapsed(start);
        ++stats.jvp_calls;
        stats.wave_workspace_bytes = std::max(stats.wave_workspace_bytes, result.stats.workspace_bytes);
        return std::move(result.traces);
    }

    std::vector<T> transpose(std::span<const T> y) {
        const auto start = Clock::now();
        auto result = FieldOperator<T>::run(solver, {FieldAction::vjp, problem.mass, y, {}, problem.wave});
        stats.vjp_seconds += elapsed(start);
        ++stats.vjp_calls;
        stats.wave_workspace_bytes = std::max(stats.wave_workspace_bytes, result.stats.workspace_bytes);
        return std::move(result.gradient);
    }

    void product(std::span<const T> x, std::span<T> y) {
        const auto data_term = transpose(forward(x));
        diffusion.apply(x, y, problem.magnitude, problem.smoothness,
                        detail::vector_threads(x.size(), problem.wave.threads));
        for (size_t i = 0; i < x.size(); ++i) {
            y[i] = active(i) ? y[i] + data_term[i] : T{};
            if (!std::isfinite(y[i])) throw std::overflow_error("Nonfinite normal operator result");
        }
    }

    LinearMap<T> preconditioner(Preconditioner kind) {
        if (kind == Preconditioner::none) return {};
        if (kind != Preconditioner::jacobi && kind != Preconditioner::ssor)
            throw std::invalid_argument("Unknown change preconditioner");
        const auto start = Clock::now();
        inv_diagonal.resize(problem.mass.size());
        for (size_t i = 0; i < inv_diagonal.size(); ++i) {
            const T diagonal = problem.magnitude + problem.smoothness*diffusion.degree(i);
            if (!std::isfinite(diagonal) || !std::isfinite(T{1}/diagonal))
                throw std::invalid_argument("Unrepresentable preconditioner diagonal");
            inv_diagonal[i] = active(i) ? T{1}/diagonal : T{};
        }
        stats.preconditioner_bytes = inv_diagonal.size()*sizeof(T);
        stats.setup_seconds = elapsed(start);
        return [this, kind](std::span<const T> r, std::span<T> z) {
            const auto t = Clock::now();
            if (kind == Preconditioner::jacobi) {
                for (size_t i = 0; i < r.size(); ++i) z[i] = inv_diagonal[i]*r[i];
            } else {
                // Solve (Q+E)y=r then (Q+E^T)z=Qy in the same buffer.
                const auto wx = diffusion.x_faces(), wz = diffusion.z_faces();
                const auto nz = diffusion.shape().nz, n = r.size();
                const T scale = problem.smoothness;
                for (size_t i = 0; i < n; ++i) {
                    T sum{};
                    if (i >= nz) sum += (scale*wx[i-nz])*z[i-nz];
                    if (i%nz) sum += (scale*wz[i-1])*z[i-1];
                    z[i] = inv_diagonal[i]*(r[i] + sum);
                }
                for (size_t i = n; i-- > 0;) {
                    T sum{};
                    if (i < n-nz) sum += (scale*wx[i])*z[i+nz];
                    if (i%nz != nz-1) sum += (scale*wz[i])*z[i+1];
                    z[i] += inv_diagonal[i]*sum;
                }
            }
            stats.apply_seconds += elapsed(t);
        };
    }
};
}  // namespace

template<class T>
std::vector<T> ChangeOperator<T>::normal(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                         std::span<const T> direction) {
    ChangeStats stats;
    System<T> system(solver, p, stats);
    if (direction.size() != p.mass.size()) throw std::invalid_argument("Expected one model direction");
    std::vector<T> x(direction.begin(), direction.end()), y(x.size());
    for (size_t i = 0; i < x.size(); ++i)
        if (!system.active(i)) x[i] = T{};
    system.product(x, y);
    return y;
}

template<class T>
ChangeResult<T> ChangeOperator<T>::solve(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                        std::span<const T> data, CGOptions options, Preconditioner kind) {
    ChangeResult<T> out;
    System<T> system(solver, p, out.stats);
    const auto rhs = system.transpose(data);
    LinearMap<T> apply = [&](auto x, auto y) { system.product(x, y); };
    out.solve = conjugate_gradient<T>(apply, rhs, options, system.preconditioner(kind));
    out.predicted = system.forward(out.solve.x);
    return out;
}

template struct ChangeOperator<float>;
template struct ChangeOperator<double>;

}  // namespace wavesleuth
