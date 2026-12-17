#include <wavesleuth/change.hpp>
#include <wavesleuth/diffusion.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {
using namespace wavesleuth;

template<class F>
void rejects_move(F action) {
    try { action(); }
    catch (const std::logic_error&) { return; }
    throw std::runtime_error("Accepted moved-from diffusion storage");
}

void no_flux() {
    Diffusion<double> a({2, 1}, .125, 1., std::vector<double>{0., 1.});
    const std::vector<double> x{1.e308, -1.e308};
    std::vector<double> y(2);
    const auto owned = std::move(a);
    rejects_move([&] { a.apply(x, y, 0., 1.); });
    rejects_move([&] { a.solve(x, .5, {}); });
    rejects_move([&] { a.assemble(1., .5); });
    owned.apply(x, y, 1., .5);
    if (y != x) throw std::runtime_error("Flux crossed an insulating interface");
    auto csr = owned.assemble(1., .5);
    const auto copy = std::move(csr);
    rejects_move([&] { csr.apply(x, y); });
    copy.apply(x, y);
    if (y != x) throw std::runtime_error("Invalid sparse identity");
}

template<class T>
void one_update() {
    // Ricker peak at step one. The only nonzero Jacobian entry is
    // -dt^2/m^2 = -1/4 at the source. Four fixed neighbours pin it.
    ForwardConfig cfg{{{{5, 5}, 4, 4}, .25, 2}, 3, 6., {{{2, 2}}, {{2, 2}}}};
    ForwardSolver<T> solver(cfg);
    std::vector<T> m(25, .5), x(25, 1), data{1, 1, -1};
    std::vector<std::uint8_t> active(25);
    active[12] = 1;
    ChangeProblem<T> problem{m, T{.03125}, T{.0625}};
    problem.wave.active = active;
    using Op = ChangeOperator<T>;
    const auto product = Op::normal(solver, problem, x);
    if (product[12] != .25 || dot<T>(x, product) != .25)
        throw std::runtime_error("Incorrect projected normal action");
    for (auto p : {Preconditioner::none, Preconditioner::jacobi, Preconditioner::ssor}) {
        auto fit = Op::solve(solver, problem, data, {}, p);
        if (fit.solve.status != "converged" || fit.solve.true_residual != 0 ||
            fit.solve.x[12] != -1 || fit.predicted[1] != .25 ||
            fit.stats.jvp_calls != 3 || fit.stats.vjp_calls != 3)
            throw std::runtime_error("Incorrect change estimate or wave counts");
    }
    data[1] = 0;
    const auto zero = Op::solve(solver, problem, data, {});
    if (zero.solve.applications || zero.solve.true_residual != 0 || norm<T>(zero.solve.x))
        throw std::runtime_error("Constant endpoint traces influenced estimate");
}
}  // namespace

int main() {
    try {
        no_flux();
        one_update<float>();
        one_update<double>();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
