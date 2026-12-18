#include <wavesleuth/mpi/shots.hpp>

#include <cmath>
#include <iostream>
#include <limits>
#include <string_view>

namespace {
using namespace wavesleuth;
using Vector = std::vector<double>;
using View = std::span<const double>;

void expect(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
}

double difference(View x, View y) {
    expect(x.size() == y.size(), "Unexpected output shape");
    Vector error(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) error[i] = x[i]-y[i];
    const double scale = norm<double>(y);
    return scale ? norm<double>(error)/scale : norm<double>(error);
}

void near(double a, double b, double tol, const char* message) {
    expect(std::abs(a-b) <= tol*std::max(std::abs(a), std::abs(b)), message);
}

template<class F>
void rejected(MPI_Comm comm, F test) {
    int caught = 0;
    try { test(); } catch (const std::exception&) { caught = 1; }
    int count;
    mpi::check(MPI_Allreduce(&caught, &count, 1, MPI_INT, MPI_SUM, comm));
    expect(count == mpi::size(comm), "A rank missed a collective error");
}

ForwardConfig survey() {
    return {{{{12, 13}, 1.1, 1.2}, .018, 4, Boundary::sponge, 2, 1.2}, 42, 7.,
            {{{.24, .56}, {.11, .72}, {.72, .32}},
             {{.37, .56}, {.19, .6}, {.6, .41}, {.75, .44}}, ShotMode::sequential}};
}

void verify(MPI_Comm comm, Execution execution, Storage storage) {
    const auto cfg = survey();
    const auto n = cfg.scheme.grid.shape.size();
    const auto stride = cfg.nt*cfg.acquisition.receivers.size();
    const auto ns = cfg.acquisition.sources.size();
    mpi::Shots shots(comm, cfg, execution);
    const auto [first, count] = shots.local_shots();
    expect(count*stride == shots.local_samples() && first+count <= ns, "Invalid shot extent");
    // Each shot belongs to exactly one rank, including when ranks outnumber shots.
    std::vector<int> cover(ns);
    for (std::size_t i = first; i < first+count; ++i) cover[i] = 1;
    mpi::check(MPI_Allreduce(MPI_IN_PLACE, cover.data(), int(ns), MPI_INT, MPI_SUM, comm));
    for (int owners : cover) expect(owners == 1, "Shot missing or repeated");

    ForwardSolver<double> serial(cfg);
    Vector m(n), u(n), v(n), lower(n), upper(n), conductivity(n);
    std::vector<std::uint8_t> active(n);
    const double step = 1.e-6;
    for (std::size_t i = 0; i < n; ++i) {
        m[i] = .42 + .013*std::cos(.75*i);
        u[i] = std::sin(.47*i);
        v[i] = std::cos(.15*i);
        lower[i] = m[i]-step*u[i];
        upper[i] = m[i]+step*u[i];
        active[i] = i%7 != 0;
        conductivity[i] = .5 + .36*std::cos(.015*i);
    }
    const auto local = [&](auto& a) { return std::span(a).subspan(first*stride, count*stride); };
    Vector data(ns*stride), weights(data.size());
    for (std::size_t i = 0; i < data.size(); ++i) {
        data[i] = .001*std::sin(.071*i);
        weights[i] = .55+.45*std::cos(.21*i);
    }
    ReverseOptions reverse{storage};
    reverse.threads = 2;
    auto full = FieldOperator<double>::run(serial, {FieldAction::predict, m});
    auto prediction = shots.run({FieldAction::predict, m});
    expect(difference(prediction.traces, local(full.traces)) < 1.e-11, "Wrong gather");
    auto tangent = shots.run({FieldAction::jvp, m, u});
    auto transpose = shots.run({FieldAction::vjp, m, local(data), {}, reverse});
    auto ref = FieldOperator<double>::run(serial, {FieldAction::vjp, m, data});
    expect(difference(transpose.gradient, ref.gradient) < 1.e-11, "Wrong transpose");
    double dot_data = dot<double>(tangent.traces, local(data));
    mpi::check(MPI_Allreduce(MPI_IN_PLACE, &dot_data, 1, MPI_DOUBLE, MPI_SUM, comm));
    near(dot_data, dot<double>(u, transpose.gradient), 1.e-11, "Dot test");

    auto loss = [&](View field) {
        return shots.run({FieldAction::loss_gradient, field, local(data), local(weights), reverse});
    };
    auto objective = loss(m);
    auto reference = FieldOperator<double>::run(serial, {FieldAction::loss_gradient, m, data, weights});
    near(objective.loss, reference.loss, 1.e-12, "Loss");
    expect(difference(objective.gradient, reference.gradient) < 1.e-11, "Objective gradient");
    expect(difference(objective.residual, local(reference.residual)) < 1.e-11, "Residual order");
    auto plus = loss(upper);
    auto minus = loss(lower);
    near((plus.loss-minus.loss)/(2*step), dot<double>(u, objective.gradient), 1.e-7, "Loss derivative");
    for (std::size_t i = 0; i < plus.traces.size(); ++i)
        plus.traces[i] = (plus.traces[i]-minus.traces[i])/(2*step);
    expect(difference(plus.traces, tangent.traces) < 1.e-7, "Tangent derivative");

    // One entirely missing receiver and one partially profiled mode per shot.
    // Local rows and the serial block-diagonal design act on the same indices.
    std::vector<std::uint8_t> mask(data.size());
    for (std::size_t i = 0; i < mask.size(); ++i) mask[i] = i%4 != 3;
    auto basis = [&](std::size_t k) {
        Vector rows(k*k*stride);
        for (std::size_t j = 0; j < k; ++j) {
            rows[(j*k+j)*stride+60] = .8;
            rows[(j*k+j)*stride+61] = .6;
        }
        return rows;
    };
    auto all_modes = basis(ns), modes = basis(count);
    Vector attenuation(ns, .4);
    reverse.active = active;
    ChangeProblem<double> global{m, 2.e-8, 6.e-6, conductivity, reverse, mask, all_modes, attenuation};
    auto part = global;
    part.observed = local(mask);
    part.nuisance = modes;
    part.attenuation = View(attenuation).subspan(first, count);
    const auto au = shots.normal(part, u);
    const auto av = shots.normal(part, v);
    near(dot<double>(u, av), dot<double>(v, au), 1.e-11, "Normal symmetry");
    expect(dot<double>(u, au) > 0, "Normal positivity");
    using Change = ChangeOperator<double>;
    expect(difference(au, Change::normal(serial, global, u)) < 1.e-11, "Prior scaled with rank count");

    CGOptions options{120, 1.e-9, 0., 2};
    for (const auto kind : {Preconditioner::none, Preconditioner::jacobi, Preconditioner::ssor}) {
        shots.reset_stats();
        const auto fit = shots.solve(part, local(data), options, kind);
        const auto& stats = shots.stats();
        const auto steps = count*(cfg.nt-2)*(fit.solve.applications+1);
        expect(stats.reverse_steps == steps && stats.forward_steps == 2*steps &&
               stats.collectives && stats.payload_bytes && stats.collective_seconds >= 0 &&
               (stats.wave_workspace_bytes != 0) == (count != 0), "Inconsistent work counters");
        if (storage == Storage::checkpoint) expect(stats.recomputed_steps == steps, "Replay count");
        const auto expected = Change::solve(serial, global, data, options, kind);
        const auto error = difference(fit.solve.x, expected.solve.x);
        expect(expected.solve.status == "converged" && fit.solve.status == "converged", "CG convergence");
        expect(error < 1.e-7, "Final reconstruction");
        expect(difference(fit.predicted, local(expected.predicted)) < 1.e-7, "Local prediction");
        expect(fit.solve.true_residual <= options.rtol*fit.solve.residuals.front(), "CG residual");
        if (mpi::rank(comm) == 0) {
            std::cout << "storage=" << int(storage) << " preconditioner=" << int(kind)
                      << " relative_model_error=" << error
                      << " relative_residual=" << fit.solve.true_residual/fit.solve.residuals.front()
                      << " iterations=" << fit.solve.residuals.size()-1 << '\n';
        }
    }

    auto limited = shots.solve(part, local(data), {1, 1.e-12});
    expect(limited.solve.status == "iteration_limit" && limited.solve.residuals.size() == 2,
           "Iteration limit");
    std::fill(data.begin(), data.end(), 0.);
    auto zero = shots.solve(part, local(data), options);
    expect(zero.solve.status == "converged" && !zero.solve.applications &&
           norm<double>(zero.solve.x) == 0, "Zero RHS");
}

void failures(MPI_Comm comm) {
    const auto cfg = survey();
    const int id = mpi::rank(comm), ranks = mpi::size(comm);
    auto bad = cfg;
    if (id == 0) bad.acquisition.sources.back().z = -1;
    rejected(comm, [&] { mpi::Shots invalid(comm, bad); });
    mpi::Shots shots(comm, cfg);
    Vector mass(cfg.scheme.grid.shape.size(), .42);
    Vector data(shots.local_samples(), .001);
    ChangeProblem<double> p{mass, 1.e-7, 1.e-5};
    const bool suspect = id == std::min(1, ranks-1);
    if (suspect) data[0] = std::numeric_limits<double>::quiet_NaN();
    rejected(comm, [&] { shots.run({FieldAction::vjp, mass, data}); });
    rejected(comm, [&] { shots.solve(p, data, {}); });
    std::fill(data.begin(), data.end(), .001);
    if (ranks > 1) {
        if (suspect) mass.back() += .01;
        rejected(comm, [&] { shots.solve(p, data, {}); });
        mass.back() = .42;
        rejected(comm, [&] { shots.solve(p, data, {std::size_t(id+1)}); });
    }
    // A failure on root during CG must release workers awaiting directions.
    rejected(comm, [&] { shots.solve(p, data, {3, -1.}); });
    // A second failure occurs after the local products have been reduced.
    p.smoothness = std::numeric_limits<double>::max();
    rejected(comm, [&] { shots.solve(p, data, {}); });
    p.smoothness = 1.e-7;
    p.wave.memory_bytes = suspect ? 1 : 0;
    rejected(comm, [&] { shots.solve(p, data, {}); });
    p.wave.memory_bytes = 0;
    const auto recovered = shots.solve(p, data, {100, 1.e-7});
    expect(recovered.solve.status == "converged", "Cannot reuse survey after a failed call");
}

void cpu_checks(MPI_Comm comm) {
    verify(comm, Execution::reference, Storage::full);
#ifdef _OPENMP
    verify(comm, Execution::openmp, Storage::checkpoint);
#else
    verify(comm, Execution::reference, Storage::checkpoint);
#endif
    failures(comm);
    // The caller may supply its own communicator with arbitrary root order.
    MPI_Comm group;
    const int id = mpi::rank(comm);
    mpi::check(MPI_Comm_split(comm, id%2, -id, &group));
    verify(group, Execution::reference, Storage::selective);
    mpi::check(MPI_Comm_free(&group));
}
}  // namespace

int main(int argc, char** argv) {
    int provided{};
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    try {
        expect(provided >= MPI_THREAD_FUNNELED, "MPI_THREAD_FUNNELED required");
        const auto comm = MPI_COMM_WORLD;
        if (argc == 2 && std::string_view(argv[1]) == "cuda") {
            expect(mpi::size(comm) == 2, "Expected one GPU rank and one CPU rank");
            const bool root = mpi::rank(comm) == 0;
            int available = root && cuda_available();
            mpi::check(MPI_Bcast(&available, 1, MPI_INT, 0, comm));
            if (!available) {
                MPI_Finalize();
                return 77;
            }
            verify(comm, root ? Execution::cuda : Execution::reference, Storage::full);
        } else {
            cpu_checks(comm);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Distributed shot verification failed: " << ex.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return MPI_Finalize();
}
