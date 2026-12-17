// Downstream project using only the installed headers and exported target.
#include <wavesleuth/batch.hpp>
#include <wavesleuth/adjoint.hpp>
#include <wavesleuth/change.hpp>
#include <wavesleuth/diffusion.hpp>
#include <iostream>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

int main() {
    using namespace wavesleuth;
    const Scheme scheme{{{17, 19}, 16, 18}, .25, 4, Boundary::sponge, 4, 8};
    ForwardConfig config{scheme, 41, .1875, {{{8, 9}}, {{8, 9}}}, true};
    const auto device = cuda_status();
    std::cout << device.description << '\n';
    auto execution = Execution::optimized;
    SearchOptions options;
#ifdef _OPENMP
    if (omp_get_max_threads() < 1) return 1;
    execution = Execution::openmp;
    options.strategy = Strategy::candidates;
    options.threads = 2;
#endif
    if (device.available) {
        execution = Execution::cuda;
        options.strategy = Strategy::batched;
        options.threads = 1;
    }
    const std::vector<double> model(17 * 19, 1.5);
    ForwardResult<double> reference, result;
    ForwardSolver<double>(config).run(model, reference);
    ForwardSolver<double>(config, execution).run(model, result);
    if (reference.traces != result.traces || reference.snapshots != result.snapshots ||
        result.traces.at(32) == 0.) return 2;

    config.save_wavefield = false;
    ForwardSolver<double> solver(config, execution);
    CircleBatch<double> batch(solver, reference.traces, {}, 1.5, options);
    const Circle circle{8, 9, 1, 1.5};
    const auto fit = batch.evaluate({&circle, 1}, Metric::l2);
    if (fit.mismatch.at(0) != 0) return 3;
    ForwardSolver<double> field(config);
    const std::vector<double> mass(model.size(), 1./(1.5*1.5));
    const auto inverse = FieldOperator<double>::run(field, {FieldAction::loss_gradient, mass, reference.traces});
    if (inverse.loss != 0 || inverse.gradient.size() != mass.size()) return 4;
    const auto fit_change = ChangeOperator<double>::solve(
        field, {mass, .1, .01}, inverse.residual, {}, Preconditioner::ssor);
    if (fit_change.solve.status != "converged" || fit_change.solve.true_residual != 0) return 5;
    Diffusion<double> prior(scheme.grid.shape, 1., 1., mass);
    if (prior.solve(model, .5, {}).status != "converged") return 6;
}
