#include <wavesleuth/mpi/shots.hpp>

#include "change_system.hpp"

#include <array>
#include <bit>
#include <climits>
#include <optional>

namespace wavesleuth::mpi {
namespace {
using std::size_t;
using std::uint64_t;
using Vector = std::vector<double>;

// Guard against accidentally combining different replicas without exchanging
// an extra copy of every field. This is a diagnostic, not a proof of equality.
struct Fingerprint {
    uint64_t value{14695981039346656037ULL};

    void word(uint64_t x) { value = std::rotl(value ^ x, 29)*1099511628211ULL; }
    void scalar(double x) { word(std::bit_cast<uint64_t>(x)); }
    void field(std::span<const double> x) {
        word(x.size());
        for (double v : x) scalar(v);
    }

    Fingerprint(uint64_t operation, std::span<const double> mass, const ReverseOptions& o) {
        word(operation);
        field(mass);
        word(o.active.size());
        for (auto flag : o.active) word(flag);
    }

    Fingerprint(bool solve, const ChangeProblem<double>& p)
        : Fingerprint(solve ? 1 : 2, p.mass, p.wave) {
        scalar(p.smoothness);
        scalar(p.magnitude);
        field(p.diffusivity);
    }
};

bool finite(std::span<const double> data) {
    return std::all_of(data.begin(), data.end(), [](double x) { return std::isfinite(x); });
}

// All collectives run on the caller's thread, outside the shared-memory work.
struct Calls {
    MPI_Comm comm;
    ShotStats& stats;
    bool root = rank(comm) == 0;

    void timed(double start, size_t bytes) {
        stats.collective_seconds += MPI_Wtime() - start;
        ++stats.collectives;
        stats.payload_bytes += bytes;
    }

    void broadcast(void* values, int count, MPI_Datatype type, size_t bytes) {
        const auto start = MPI_Wtime();
        check(MPI_Bcast(values, count, type, 0, comm));
        timed(start, bytes);
    }

    void broadcast(std::span<double> values) {
        broadcast(values.data(), int(values.size()), MPI_DOUBLE, values.size_bytes());
    }

    void sum(std::span<double> values, bool root_only = false) {
        const auto start = MPI_Wtime();
        const int n = int(values.size());
        if (root_only) {
            check(MPI_Reduce(root ? MPI_IN_PLACE : values.data(), root ? values.data() : nullptr,
                             n, MPI_DOUBLE, MPI_SUM, 0, comm));
        } else {
            check(MPI_Allreduce(MPI_IN_PLACE, values.data(), n, MPI_DOUBLE, MPI_SUM, comm));
        }
        timed(start, values.size_bytes());
    }

    // Catch rank-local failures before the next collective. No participant
    // can exit early while another is waiting for a data reduction.
    template<class F>
    bool ready(F local) {
        int ok = 1, all;
        try { local(); } catch (...) { ok = 0; }
        const auto start = MPI_Wtime();
        check(MPI_Allreduce(&ok, &all, 1, MPI_INT, MPI_MIN, comm));
        timed(start, sizeof(int));
        return all != 0;
    }

    template<class F>
    void together(const char* message, F local) {
        if (!ready(local)) throw std::invalid_argument(message);
    }

    void agree(Fingerprint local) {
        uint64_t reference = local.value;
        broadcast(&reference, 1, MPI_UINT64_T, sizeof(reference));
        const auto start = MPI_Wtime();
        require_all(comm, reference == local.value, "Inconsistent MPI model or operation");
        timed(start, sizeof(int));
    }

    void share_result(CGResult<double>& fit, size_t n) {
        // Counts fit MPI's int model and iteration limits, checked on entry.
        std::array<uint64_t, 4> meta{fit.residuals.size(), fit.applications, fit.restarts, fit.status.size()};
        broadcast(meta.data(), int(meta.size()), MPI_UINT64_T, sizeof(meta));
        together("Cannot allocate the distributed CG result", [&] {
            fit.x.resize(n);
            fit.residuals.resize(meta[0]);
            fit.applications = meta[1];
            fit.restarts = meta[2];
            fit.status.resize(meta[3]);
        });
        broadcast(fit.status.data(), int(fit.status.size()), MPI_CHAR, fit.status.size());
        broadcast({&fit.true_residual, 1});
        broadcast(fit.residuals);
        broadcast(fit.x);
    }
};

// Empty ranks own neither a wave solver nor a trace metric. They contribute
// a zero model to each reduction but participate in every control message.
struct LocalData {
    std::optional<detail::LocalJacobian<double>> jacobian;
    size_t n;

    LocalData(ForwardSolver<double>* solver, const ChangeProblem<double>& p, ChangeStats& stats)
        : n(p.mass.size()) {
        if (solver) jacobian.emplace(*solver, p, stats);
        else if (!p.observed.empty() || !p.nuisance.empty() || !p.attenuation.empty())
            throw std::invalid_argument("Empty ranks must supply empty local data weights");
    }

    Vector transpose(std::span<const double> y) {
        return jacobian ? jacobian->weighted_transpose(y) : Vector(n);
    }

    Vector product(std::span<const double> x) {
        return jacobian ? jacobian->weighted_transpose(jacobian->forward(x)) : Vector(n);
    }

    void account(ShotStats& stats) const {
        if (!jacobian) return;
        const auto& s = jacobian->stats;
        stats.wave_seconds += s.jvp_seconds+s.vjp_seconds;
        stats.wave_workspace_bytes = std::max(stats.wave_workspace_bytes, s.wave_workspace_bytes);
        stats.forward_steps += jacobian->steps.forward_steps;
        stats.reverse_steps += jacobian->steps.reverse_steps;
        stats.recomputed_steps += jacobian->steps.recomputed_steps;
    }
};
}  // namespace

Shots::Shots(MPI_Comm parent, const ForwardConfig& cfg, Execution path)
    : team_(parent), grid_(cfg.scheme.grid),
      shots_(block(cfg.acquisition.sources.size(), rank(team_.get()), size(team_.get()))) {
    const auto comm = team_.get();
    require_survey(comm, cfg);
    if (cfg.save_wavefield || cfg.acquisition.mode != ShotMode::sequential ||
        cfg.acquisition.sources.empty() || grid_.shape.size() > INT_MAX)
        throw std::invalid_argument("Expected a nonempty sequential trace survey with at most INT_MAX cells");
    bool valid = true;
    try {
        if (shots_.count) {
            if (path != Execution::reference && path != Execution::openmp && path != Execution::cuda)
                throw std::invalid_argument("Unsupported field backend");
            if (path == Execution::openmp) {
                int provided;
                check(MPI_Query_thread(&provided));
                if (provided < MPI_THREAD_FUNNELED)
                    throw std::invalid_argument("OpenMP shots need MPI_THREAD_FUNNELED");
            }
            const auto start = cfg.acquisition.sources.begin()+shots_.first;
            ForwardConfig local{cfg.scheme, cfg.nt, cfg.frequency,
                {{start, start+shots_.count}, cfg.acquisition.receivers, ShotMode::sequential}};
            solver_ = std::make_unique<ForwardSolver<double>>(std::move(local), path);
            samples_ = shots_.count*cfg.nt*cfg.acquisition.receivers.size();
        }
    } catch (...) { valid = false; }
    require_all(comm, valid, "Cannot construct local shot solver");
}

FieldResult<double> Shots::run(const FieldRequest<double>& request) {
    Calls calls{team_.get(), stats_};
    const auto action = request.action;
    Fingerprint id(3+uint64_t(action), request.mass, request.options);
    if (action == FieldAction::jvp) id.field(request.input);
    calls.agree(id);
    const bool reverse = action == FieldAction::vjp || action == FieldAction::loss_gradient;
    FieldResult<double> out;
    calls.together("Invalid or failed local shot calculation", [&] {
        if (solver_) {
            const auto start = MPI_Wtime();
            out = FieldOperator<double>::run(*solver_, request);
            stats_.wave_seconds += MPI_Wtime()-start;
            stats_.wave_workspace_bytes = std::max(stats_.wave_workspace_bytes, out.stats.workspace_bytes);
            stats_.forward_steps += out.stats.forward_steps;
            stats_.reverse_steps += out.stats.reverse_steps;
            stats_.recomputed_steps += out.stats.recomputed_steps;
        } else {
            if ((action != FieldAction::jvp && !request.input.empty()) || !request.weights.empty())
                throw std::invalid_argument("Expected no observations on an empty rank");
            if (reverse) out.gradient.resize(grid_.shape.size());
            out.stats.workers = 0;
        }
    });
    if (reverse) {
        calls.sum(out.gradient);
        if (action == FieldAction::loss_gradient) calls.sum({&out.loss, 1});
        if (!finite(out.gradient) || !std::isfinite(out.loss))
            throw std::overflow_error("Nonfinite reduced gradient or objective");
    }
    return out;
}

Vector Shots::normal(const ChangeProblem<double>& p, std::span<const double> direction) {
    Calls calls{team_.get(), stats_};
    Fingerprint id(false, p);
    id.field(direction);
    calls.agree(id);
    ChangeStats work;
    std::optional<detail::ChangePrior<double>> prior;
    Vector x, data_term, y;
    calls.together("Failed local normal product", [&] {
        prior.emplace(grid_, p, work);
        x = prior->restrict_model(direction);
        LocalData data(solver_.get(), p, work);
        data_term = data.product(x);
        data.account(stats_);
        y.resize(x.size());
    });
    calls.sum(data_term);
    calls.together("Failed global normal product", [&] { prior->combine(x, data_term, y); });
    return y;
}

ChangeResult<double> Shots::solve(const ChangeProblem<double>& p, std::span<const double> data,
                                  CGOptions options, Preconditioner kind) {
    Calls calls{team_.get(), stats_};
    Fingerprint id(true, p);
    id.word(options.max_iterations);
    id.scalar(options.rtol);
    id.scalar(options.atol);
    id.word(uint64_t(options.threads));
    id.word(uint64_t(kind));
    calls.agree(id);
    if (options.max_iterations >= INT_MAX) throw std::invalid_argument("Too many MPI CG iterations");
    const auto n = grid_.shape.size();
    ChangeResult<double> out;
    std::optional<LocalData> local;
    std::optional<detail::ChangePrior<double>> prior;
    Vector rhs;
    calls.together("Invalid change problem or failed local adjoint", [&] {
        if (data.size() != samples_) throw std::invalid_argument("Invalid local sample count");
        if (calls.root) prior.emplace(grid_, p, out.stats);
        local.emplace(solver_.get(), p, out.stats);
        rhs = local->transpose(data);
    });
    calls.sum(rhs, true);

    // The root owns the Krylov vectors, inner products and stopping test.
    // A converged solve, breakdown or exception cannot leave another rank
    // taking a different branch based on its own floating-point arithmetic.
    enum Command { apply, done, failed };
    auto command = [&](int op) {
        calls.broadcast(&op, 1, MPI_INT, sizeof(op));
        return op;
    };
    auto product = [&](std::span<const double> x, std::span<double> y) {
        // MPI_Bcast never writes to the root buffer.
        calls.broadcast({const_cast<double*>(x.data()), n});
        Vector term;
        if (!calls.ready([&] { term = local->product(x); })) {
            if (calls.root) throw std::runtime_error("Failed local CG wave action");
            return;  // Wait for the root's failure command.
        }
        calls.sum(term, true);
        if (calls.root) prior->combine(x, term, y);
    };

    if (calls.root) {
        try {
            out.solve = conjugate_gradient<double>([&](auto x, auto y) {
                command(apply);
                product(x, y);
            }, rhs, options, prior->preconditioner(kind));
        } catch (...) {
            command(failed);
            throw;
        }
        command(done);
    } else {
        for (;;) {
            const int op = command(0);
            if (op == done) break;
            if (op == failed) throw std::runtime_error("Distributed CG failed");
            // Only rank zero needs the reduced RHS. Other members reuse
            // their local contribution as the next direction buffer.
            product(rhs, {});
        }
    }
    calls.share_result(out.solve, n);
    calls.together("Failed to predict the distributed change", [&] {
        if (solver_) out.predicted = local->jacobian->forward(out.solve.x);
    });
    local->account(stats_);
    return out;
}

}  // namespace wavesleuth::mpi
