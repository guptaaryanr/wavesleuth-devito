#include "change_system.hpp"

namespace wavesleuth {
namespace {
template<class T>
struct System {
    detail::ChangePrior<T> prior;
    detail::LocalJacobian<T> jacobian;

    System(ForwardSolver<T>& s, const ChangeProblem<T>& p, ChangeStats& stats)
        : prior(s.config().scheme.grid, p, stats), jacobian(s, p, stats) {}

    void product(std::span<const T> x, std::span<T> y) {
        prior.combine(x, jacobian.weighted_transpose(jacobian.forward(x)), y);
    }

    CGResult<T> solve(std::span<const T> rhs, CGOptions options, Preconditioner kind) {
        LinearMap<T> apply = [&](auto x, auto y) { product(x, y); };
        return conjugate_gradient<T>(apply, rhs, options, prior.preconditioner(kind));
    }
};
}  // namespace

template<class T>
std::vector<T> ChangeOperator<T>::normal(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                         std::span<const T> direction) {
    ChangeStats stats;
    System<T> system(solver, p, stats);
    std::vector<T> y(p.mass.size());
    system.product(system.prior.restrict_model(direction), y);
    return y;
}

template<class T>
ChangeResult<T> ChangeOperator<T>::solve(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                        std::span<const T> data, CGOptions options, Preconditioner kind) {
    ChangeResult<T> out;
    System<T> system(solver, p, out.stats);
    out.solve = system.solve(system.jacobian.weighted_transpose(data), options, kind);
    out.predicted = system.jacobian.forward(out.solve.x);
    return out;
}

template<class T>
ChangeResult<T> ChangeOperator<T>::solve_normal(ForwardSolver<T>& solver, const ChangeProblem<T>& p,
                                               std::span<const T> rhs, CGOptions options, Preconditioner kind) {
    // A zero probe or iteration limit skips all wave calls.
    FieldOperator<T>::check_reverse(solver, p.mass, p.wave);
    ChangeResult<T> out;
    System<T> system(solver, p, out.stats);
    out.solve = system.solve(system.prior.restrict_model(rhs), options, kind);
    return out;
}

template struct ChangeOperator<float>;
template struct ChangeOperator<double>;

}  // namespace wavesleuth
