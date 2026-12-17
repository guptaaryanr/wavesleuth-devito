#include <wavesleuth/change.hpp>
#include <wavesleuth/diffusion.hpp>
#include "parallel.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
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

// Profile out acquisition errors on the observed trace subspace.
// Keep the raw prediction intact and never form a trace-by-trace matrix.
template<class T>
class TraceMetric {
    const ChangeProblem<T>& problem;
    size_t count;
    std::vector<T> weighted;
    std::vector<double> coefficients;

    std::span<const T> row(size_t i) const {
        return problem.nuisance.subspan(i*count, count);
    }

public:
    TraceMetric(const ForwardSolver<T>& solver, const ChangeProblem<T>& p) : problem(p) {
        const auto& cfg = solver.config();
        // This product is checked for overflow by ForwardSolver.
        count = solver.gathers()*cfg.nt*cfg.acquisition.receivers.size();
        const auto mask = p.observed;
        if (!count || (!mask.empty() && (mask.size() != count ||
                !std::all_of(mask.begin(), mask.end(), [](auto v) { return v <= 1; }))))
            throw std::invalid_argument("Expected a Boolean mask matching the survey samples");
        const size_t rank = p.attenuation.size();
        if (rank > count || p.nuisance.size()%count || p.nuisance.size()/count != rank)
            throw std::invalid_argument("Expected one attenuation per nuisance row");
        const double tolerance = std::max(1.e-12, 8.*std::numeric_limits<T>::epsilon());
        for (size_t i = 0; i < rank; ++i) {
            if (!(p.attenuation[i] >= 0 && p.attenuation[i] <= 1))
                throw std::invalid_argument("Nuisance attenuation must be in [0,1]");
            if (!mask.empty())
                for (size_t k = 0; k < count; ++k)
                    if (!mask[k] && row(i)[k] != T{})
                        throw std::invalid_argument("Nuisance basis must vanish on missing samples");
            for (size_t j = 0; j <= i; ++j) {
                const double gram = dot<T>(row(i), row(j));
                if (!(std::abs(gram - (i == j ? 1. : 0.)) <= tolerance))
                    throw std::invalid_argument("Expected finite orthonormal nuisance rows");
            }
        }
        coefficients.resize(rank);
    }

    std::span<const T> apply(std::span<const T> y) {
        const auto mask = problem.observed;
        if (mask.empty() && coefficients.empty()) return y;
        if (y.size() != count || !std::all_of(y.begin(), y.end(), [](T v) { return std::isfinite(v); }))
            throw std::invalid_argument("Expected finite survey data, including fillers for missing samples");
        weighted.resize(count);
        // Every coefficient uses the original y, even for partial attenuation.
        for (size_t i = 0; i < coefficients.size(); ++i)
            coefficients[i] = problem.attenuation[i]*dot<T>(row(i), y);
        for (size_t k = 0; k < count; ++k) {
            double value = mask.empty() || mask[k] ? y[k] : 0.;
            for (size_t i = 0; i < coefficients.size(); ++i)
                value -= coefficients[i]*row(i)[k];
            weighted[k] = T(value);
        }
        return weighted;
    }
};

// Operate in full-sized arrays with exact zeros off the active subspace.
// The Krylov initial guess, b, H and both inverse maps preserve this invariant.
template<class T>
struct System {
    ForwardSolver<T>& solver;
    const ChangeProblem<T>& problem;
    ChangeStats& stats;
    Diffusion<T> diffusion;
    TraceMetric<T> metric;
    std::vector<T> inv_diagonal;

    System(ForwardSolver<T>& s, const ChangeProblem<T>& p, ChangeStats& stats)
        : solver(s), problem(p), stats(stats), diffusion(prior(s.config().scheme.grid, p)), metric(s, p) {}

    bool active(size_t i) const {
        return problem.wave.active.empty() || problem.wave.active[i];
    }

    std::vector<T> restrict_model(std::span<const T> v) const {
        if (v.size() != problem.mass.size() || !std::all_of(v.begin(), v.end(), [](T x) { return std::isfinite(x); }))
            throw std::invalid_argument("Expected a finite full-grid model vector");
        std::vector<T> x(v.begin(), v.end());
        for (size_t i = 0; i < x.size(); ++i)
            if (!active(i)) x[i] = T{};
        return x;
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

    std::vector<T> weighted_transpose(std::span<const T> y) {
        const auto input = metric.apply(y);
        const auto start = Clock::now();
        auto result = FieldOperator<T>::run(solver, {FieldAction::vjp, problem.mass, input, {}, problem.wave});
        stats.vjp_seconds += elapsed(start);
        ++stats.vjp_calls;
        stats.wave_workspace_bytes = std::max(stats.wave_workspace_bytes, result.stats.workspace_bytes);
        return std::move(result.gradient);
    }

    void product(std::span<const T> x, std::span<T> y) {
        const auto data_term = weighted_transpose(forward(x));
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

    CGResult<T> solve(std::span<const T> rhs, CGOptions options, Preconditioner kind) {
        LinearMap<T> apply = [&](auto x, auto y) { product(x, y); };
        return conjugate_gradient<T>(apply, rhs, options, preconditioner(kind));
    }
};
}  // namespace

template<class T>
std::vector<T> ChangeOperator<T>::normal(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                         std::span<const T> direction) {
    ChangeStats stats;
    System<T> system(solver, p, stats);
    std::vector<T> y(p.mass.size());
    system.product(system.restrict_model(direction), y);
    return y;
}

template<class T>
ChangeResult<T> ChangeOperator<T>::solve(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                        std::span<const T> data, CGOptions options, Preconditioner kind) {
    ChangeResult<T> out;
    System<T> system(solver, p, out.stats);
    out.solve = system.solve(system.weighted_transpose(data), options, kind);
    out.predicted = system.forward(out.solve.x);
    return out;
}

template<class T>
ChangeResult<T> ChangeOperator<T>::solve_normal(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                               std::span<const T> rhs, CGOptions options, Preconditioner kind) {
    // A zero probe or iteration limit skips all wave calls.
    FieldOperator<T>::check_reverse(solver, p.mass, p.wave);
    ChangeResult<T> out;
    System<T> system(solver, p, out.stats);
    out.solve = system.solve(system.restrict_model(rhs), options, kind);
    return out;
}

template struct ChangeOperator<float>;
template struct ChangeOperator<double>;

}  // namespace wavesleuth
