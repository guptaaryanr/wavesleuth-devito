#include <wavesleuth/mpi/ensemble.hpp>
#include <wavesleuth/mpi/shots.hpp>
#include <wavesleuth/mpi/spatial.hpp>

#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numeric>

#ifdef __linux__
#include <sched.h>
#include <sys/resource.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
using namespace wavesleuth;
using std::size_t;
using Vector = std::vector<double>;
using mpi::check;

// Fresh process per case. Reference runs follow all timing and RSS samples.
struct Case {
    std::string problem, method;
    int threads, repeats;
    bool weak;
    int id = mpi::rank(MPI_COMM_WORLD), ranks = mpi::size(MPI_COMM_WORLD);
};

struct Sample {
    double work{}, collectives{}, halo{};
    size_t bytes{}, workspace{}, steps{}, iterations{};
    double residual{};
};

size_t rss_kib() {
#ifdef __linux__
    rusage usage{};
    if (!getrusage(RUSAGE_SELF, &usage)) return usage.ru_maxrss;
#endif
    return 0;
}

int distinct_cpus(int threads) {
    // Sample actual worker placements after MPI initialization, before timing.
#ifdef __linux__
    std::array<int, CPU_SETSIZE> seen{};
    int workers = 1;
#ifdef _OPENMP
#pragma omp parallel num_threads(threads)
    {
#pragma omp single
        workers = omp_get_num_threads();
        const int cpu = sched_getcpu();
        if (cpu >= 0 && cpu < CPU_SETSIZE) {
#pragma omp atomic write
            seen[cpu] = 1;
        }
    }
#else
    const int cpu = sched_getcpu();
    if (cpu >= 0 && cpu < CPU_SETSIZE) seen[cpu] = 1;
#endif
    mpi::require_all(MPI_COMM_WORLD, workers == threads, "Unexpected OpenMP team size");
    check(MPI_Allreduce(MPI_IN_PLACE, seen.data(), CPU_SETSIZE, MPI_INT, MPI_MAX, MPI_COMM_WORLD));
    return std::accumulate(seen.begin(), seen.end(), 0);
#else
    (void)threads;
    return 0;
#endif
}

double discrepancy(const Vector& values, const Vector& reference) {
    if (values.size() != reference.size()) throw std::runtime_error("Output size changed");
    double sum = 0, diff = 0;
    for (size_t i = 0; i < values.size(); ++i) {
        sum += reference[i]*reference[i];
        diff += (values[i]-reference[i])*(values[i]-reference[i]);
    }
    if (!(sum > 0)) throw std::runtime_error("Empty signal in benchmark");
    return std::sqrt(diff/sum);
}

template<class Run, class Verify>
void measure(const Case& job, const ForwardConfig& cfg, size_t tasks, Run run, Verify verify) {
    const int distinct = distinct_cpus(job.threads);
    enum { wall, work, collective, halo, barrier, bytes, workspace, rss, steps, iters, residual, count };
    using Record = std::array<double, count>;
    std::vector<std::pair<Record, Record>> results;
    for (int rep = -1; rep < job.repeats; ++rep) {
        check(MPI_Barrier(MPI_COMM_WORLD));
        const double start = MPI_Wtime();
        const Sample stats = run();
        const double end = MPI_Wtime();
        check(MPI_Barrier(MPI_COMM_WORLD));
        const double waited = MPI_Wtime()-end;
        if (rep < 0) continue;
        const Record row{end-start, stats.work, stats.collectives, stats.halo, waited,
                         double(stats.bytes), double(stats.workspace), double(rss_kib()),
                         double(stats.steps), double(stats.iterations), stats.residual};
        Record max{}, sum{};
        check(MPI_Reduce(row.data(), max.data(), count, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD));
        check(MPI_Reduce(row.data(), sum.data(), count, MPI_DOUBLE, MPI_SUM, 0, MPI_COMM_WORLD));
        if (job.id == 0) results.emplace_back(max, sum);
    }
    const auto error = verify();
    if (job.id) return;
    if (!std::isfinite(error) || error > (job.problem == "inverse" ? 1.e-5 : 1.e-11))
        throw std::runtime_error("Disagreement with serial reference " + std::to_string(error));
    std::cout << "problem,method,scaling,ranks,threads,cpus,nx,nz,nt,tasks,repeat,wall_s,mean_work_s,"
                 "max_work_s,mean_collective_s,mean_halo_s,max_barrier_s,max_payload_B,max_workspace_B,"
                 "sum_workspace_B,max_rss_KiB,sum_rss_KiB,steps,iterations,residual,relative_error\n";
    const auto [nx,nz] = cfg.scheme.grid.shape;
    int rep = 0;
    for (const auto& [max,sum] : results) {
        std::cout << std::setprecision(10) << job.problem << ',' << job.method << ','
                  << (job.weak ? "weak" : "strong") << ',' << job.ranks << ',' << job.threads << ','
                  << distinct << ',' << nx << ',' << nz << ',' << cfg.nt << ',' << tasks << ',' << rep++
                  << ',' << max[wall] << ',' << sum[work]/job.ranks << ',' << max[work] << ','
                  << sum[collective]/job.ranks << ',' << sum[halo]/job.ranks << ',' << max[barrier]
                  << ',' << max[bytes] << ',' << max[workspace] << ',' << sum[workspace] << ','
                  << max[rss] << ',' << sum[rss] << ',' << sum[steps] << ',' << max[iters]
                  << ',' << max[residual] << ',' << error << '\n';
    }
}

void spatial(const Case& job) {
    const auto mode = job.method == "overlap" ? mpi::Exchange::overlap : mpi::Exchange::blocking;
    if (mode == mpi::Exchange::blocking && job.method != "blocking")
        throw std::invalid_argument("Choose blocking or overlap");
    const bool small = job.problem == "small", large = job.problem == "large";
    const size_t nx = job.weak ? 128*job.ranks : small ? 96 : large ? 960 : 384;
    const size_t nz = job.weak ? 384 : small ? 96 : large ? 768 : 320;
    const double middle = .5*nx-.45;
    ForwardConfig cfg{{{{nx,nz}, nx-1., nz-1.}, .14, 4, Boundary::sponge, 8, .3},
                      122, .35, {{{middle, .5*nz}}, {}, ShotMode::sequential}};
    for (int i = -8; i <= 8; ++i)
        cfg.acquisition.receivers.push_back({middle+1.8*i, .5*nz+9.25});
    auto velocity = [=](mpi::Block block) {
        Vector v(block.count*nz);
        for (size_t i = 0; i < v.size(); ++i)
            v[i] = 2.65 + .04*std::sin(.05*(block.first+i/nz)+.021*(i%nz));
        return v;
    };
    mpi::SpatialSolver<double> solver(MPI_COMM_WORLD, cfg, job.threads);
    auto local = velocity(solver.rows());
    ForwardResult<double> output;
    measure(job, cfg, 1, [&] {
        const auto s = solver.run(local, output, mode);
        return Sample{s.compute_seconds, s.collective_seconds, s.halo_seconds, s.halo_bytes,
                      s.workspace_bytes, solver.rows().count*(cfg.nt-2)};
    }, [&] {
        if (job.id) return 0.;
        ForwardSolver<double> serial(cfg);
        ForwardResult<double> ref;
        serial.run(velocity({0,nx}), ref);
        return discrepancy(output.traces, ref.traces);
    });
}

ForwardConfig crosswell(size_t shots, bool fine) {
    const size_t r = fine ? 2 : 1;
    ForwardConfig cfg{{{{48*r+1,40*r+1}, 48.,40.}, .1, 4, Boundary::sponge, 7*r, .3},
                      261, .2, {{}, {}, ShotMode::sequential}};
    for (size_t i = 0; i < shots; ++i)
        cfg.acquisition.sources.push_back({9., shots > 1 ? 9.+22.*i/(shots-1) : 20.});
    for (int i = 0; i < 13; ++i) cfg.acquisition.receivers.push_back({39.,8.+2.*i});
    return cfg;
}

Vector model(Shape2D shape, double peak) {
    Vector m(shape.size());
    for (size_t k = 0; k < m.size(); ++k) {
        const double x = 48.*(k/shape.nz)/(shape.nx-1)-24, z = 40.*(k%shape.nz)/(shape.nz-1)-20;
        const double v = 2.7-.05*std::exp(-.05*(z+.16*x)*(z+.16*x))-peak*std::exp(-.03*x*x-.09*z*z);
        m[k] = 1/(v*v);
    }
    return m;
}

void shots(const Case& job) {
    const bool solve = job.problem == "inverse";
    const auto cfg = crosswell(job.weak ? 2*job.ranks : 8, !solve);
    const auto m = model(cfg.scheme.grid.shape, 0.), changed = model(cfg.scheme.grid.shape, .05);
    const auto path = job.threads > 1 ? Execution::openmp : Execution::reference;
    mpi::Shots domain(MPI_COMM_WORLD, cfg, path);
    auto data = domain.run({FieldAction::predict, changed}).traces;
    if (solve) {
        const auto base = domain.run({FieldAction::predict, m}).traces;
        for (size_t i = 0; i < data.size(); ++i) data[i] -= base[i];
    }
    const double scale = cfg.acquisition.sources.size()/8.;
    ChangeProblem<double> p{m, .2*scale, .02*scale};
    std::vector<std::uint8_t> active(m.size());
    if (solve) {
        for (size_t i = 0; i < active.size(); ++i) {
            const size_t x = i/41, z = i%41;
            active[i] = x >= 10 && x <= 38 && z >= 8 && z <= 32;
        }
        p.wave.active = active;
    }
    if (job.method == "checkpoint") p.wave.storage = Storage::checkpoint;
    else if (job.method != "full") throw std::invalid_argument("Choose full or checkpoint");
    p.wave.threads = job.threads;
    const CGOptions options{100, 1.e-7};
    Vector values;
    measure(job, cfg, cfg.acquisition.sources.size(), [&] {
        domain.reset_stats();
        size_t iterations = 0;
        double residual = 0.;
        if (solve) {
            auto result = domain.solve(p, data, options);
            auto& fit = result.solve;
            if (fit.status != "converged") throw std::runtime_error(fit.status);
            iterations = fit.residuals.size()-1;
            residual = fit.true_residual/fit.residuals.front();
            values = std::move(fit.x);
        } else {
            auto result = domain.run({FieldAction::loss_gradient, m, data, {}, p.wave});
            values = std::move(result.gradient);
        }
        const auto& s = domain.stats();
        return Sample{s.wave_seconds, s.collective_seconds, 0., s.payload_bytes, s.wave_workspace_bytes,
                      s.forward_steps+s.reverse_steps+s.recomputed_steps, iterations, residual};
    }, [&] {
        if (job.id) return 0.;
        ForwardSolver<double> serial(cfg);
        auto observed = FieldOperator<double>::run(serial, {FieldAction::predict, changed}).traces;
        if (!solve)
            return discrepancy(values, FieldOperator<double>::run(serial,
                {FieldAction::loss_gradient, m, observed}).gradient);
        auto base = FieldOperator<double>::run(serial, {FieldAction::predict, m}).traces;
        for (size_t i = 0; i < base.size(); ++i) observed[i] -= base[i];
        p.wave = {};
        p.wave.active = active;
        auto result = ChangeOperator<double>::solve(serial, p, observed, options);
        if (result.solve.status != "converged") throw std::runtime_error("Serial fit failed");
        return discrepancy(values, result.solve.x);
    });
}

void ensemble(const Case& job) {
    if (job.threads != 1) throw std::invalid_argument("Use one thread per ensemble rank");
    const auto schedule = job.method == "cyclic" ? mpi::Schedule::cyclic : mpi::Schedule::block;
    if (schedule == mpi::Schedule::block && job.method != "block")
        throw std::invalid_argument("Choose block or cyclic");
    // A sorted catalogue. The last quarter uses five source depths instead of one.
    const size_t count = job.weak ? 24*job.ranks : 96;
    const auto cfg = crosswell(1, false);
    ForwardSolver<double> cheap(cfg), costly(crosswell(5, false));
    size_t steps = 0, peak = 0;
    auto trial = [&](std::uint64_t index, std::span<double> row) {
        auto& solver = index < 3*count/4 ? cheap : costly;
        const auto mass = model(cfg.scheme.grid.shape, .001*(1+index%97));
        const auto output = FieldOperator<double>::run(solver, {FieldAction::predict, mass});
        steps += output.stats.forward_steps;
        peak = std::max(peak, output.stats.workspace_bytes);
        row[0] = norm<double>(output.traces);
    };
    Vector values;
    measure(job, cfg, count, [&] {
        steps = peak = 0;
        auto result = mpi::ensemble(MPI_COMM_WORLD, 0, count, 1, schedule, trial);
        values = std::move(result.rows);
        return Sample{result.work_seconds, result.collective_seconds, 0., sizeof(double)*result.local_trials,
                      peak, steps};
    }, [&] {
        if (job.id) return 0.;
        Vector expected(count);
        for (size_t i = 0; i < count; ++i) trial(i, std::span(expected).subspan(i, 1));
        return discrepancy(values, expected);
    });
}
}  // namespace

int main(int argc, char** argv) {
    int level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    try {
        if (argc != 6 || level < MPI_THREAD_FUNNELED)
            throw std::invalid_argument("Expected problem method threads repetitions strong|weak, FUNNELED");
        Case job{argv[1], argv[2], std::stoi(argv[3]), std::stoi(argv[4]), std::string(argv[5]) == "weak"};
        if (job.threads < 1 || job.repeats < 1 || (!job.weak && std::string(argv[5]) != "strong"))
            throw std::invalid_argument("Invalid benchmark arguments");
        if (job.problem == "inverse" || job.problem == "gradient") shots(job);
        else if (job.problem == "ensemble") ensemble(job);
        else if (job.problem == "small" || job.problem == "medium" || job.problem == "large") spatial(job);
        else throw std::invalid_argument("Unknown benchmark");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return MPI_Finalize();
}
