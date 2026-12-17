#include <wavesleuth/adjoint.hpp>
#include "device.hpp"
#include "stencil.hpp"

#include <algorithm>
#include <cfenv>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavesleuth {
namespace {
using std::size_t;

void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

size_t mul(size_t a, size_t b) {
    if (b && a > SIZE_MAX/b) throw std::overflow_error("Field workspace size overflow");
    return a*b;
}

size_t add(size_t a, size_t b) {
    if (a > SIZE_MAX-b) throw std::overflow_error("Field workspace size overflow");
    return a+b;
}

bool reverse(FieldAction action) {
    return action == FieldAction::loss_gradient || action == FieldAction::vjp;
}

template<class T>
bool finite(std::span<const T> x) {
    return std::all_of(x.begin(), x.end(), [](T v) { return std::isfinite(v); });
}

template<class T>
void validate(const ForwardConfig& cfg, const FieldRequest<T>& r, size_t data) {
    const auto& scheme = cfg.scheme;
    const auto& grid = scheme.grid;
    const auto [nx, nz] = grid.shape;
    const auto n = grid.shape.size();
    require(!cfg.save_wavefield, "Field operations require save_wavefield=false");
    require(r.mass.size() == n, "Expected one squared-slowness field");
    const auto k = scheme.dt;
    const double ix = (nx-1)/grid.extent_x, iz = (nz-1)/grid.extent_z;
    const double bound = scheme.space_order == 2 ? 1 : std::sqrt(.75);
    const T peak = scheme.boundary == Boundary::sponge && scheme.sponge_width
        ? T(k)*T(scheme.sponge_strength) : T{};
    T minimum = r.mass.front();
    for (T m : r.mass) {
        require(std::isnormal(m) && m > 0 && std::isfinite(m+peak), "Invalid squared slowness or damping");
        minimum = std::min(minimum, m);
    }
    const double c = 1/std::sqrt(double(minimum));
    const double stored_cfl = std::sqrt(double(T(k*k))) / std::sqrt(double(minimum)) * std::hypot(
        std::sqrt(double(T(ix*ix))), std::sqrt(double(T(iz*iz))));
    require(c*k*std::hypot(ix, iz) < bound && stored_cfl < bound, "Model violates the CFL limit");

    const auto a = r.action;
    require(reverse(a) || a == FieldAction::predict || a == FieldAction::jvp, "Unknown field operation");
    const auto expected = reverse(a) ? data : a == FieldAction::jvp ? n : 0;
    require(r.input.size() == expected && finite(r.input), "Invalid perturbation, seed or observations");
    if (!r.weights.empty()) {
        require(a == FieldAction::loss_gradient && r.weights.size() == data, "Unexpected data weights");
        for (T weight : r.weights)
            require(std::isfinite(weight) && weight >= 0, "Weights must be finite and nonnegative");
    }
    const auto& o = r.options;
    require(o.threads > 0, "Expected a positive thread limit");
    require(o.active.empty() || (reverse(a) && o.active.size() == n), "Invalid active region");
    for (auto flag : o.active) require(flag <= 1, "Expected a Boolean active mask");
    require(o.storage == Storage::full || (reverse(a) && (o.storage == Storage::selective ||
            o.storage == Storage::checkpoint || o.storage == Storage::recompute)), "Invalid storage mode");
    require(!o.interval || (o.storage == Storage::checkpoint && o.interval <= cfg.nt-2),
            "Specify an interval in [1, nt-2] only with checkpoint storage");
}

struct Layout {
    size_t nodes, steps, active, history{}, interval{}, replay{}, workspace{};

    Layout(size_t n, size_t s, FieldAction action, const ReverseOptions& o)
        : nodes(n), steps(s), active(o.active.empty() ? n : std::count(o.active.begin(), o.active.end(), 1)) {
        if (reverse(action)) {
            switch (o.storage) {
            case Storage::full:
                history = mul(n, s+2);
                break;
            case Storage::selective:
                history = mul(active, s);
                break;
            case Storage::checkpoint: {
                // The starting pair is known to be zero. Store later block
                // boundaries and the local coefficients for one replayed block.
                auto cost = [&](size_t length) {
                    return add(mul(2, mul(n, (s-1)/length)), mul(active, length));
                };
                interval = o.interval;
                if (!interval) {
                    // For fixed floor((s-1)/i), cost is least at the first i.
                    interval = s;
                    for (size_t i = 1; i < s; i = (s-1)/((s-1)/i) + 1)
                        if (cost(i) < cost(interval)) interval = i;
                }
                history = cost(interval);
                replay = s;
                break;
            }
            case Storage::recompute:
                // Use the final triple directly, replay all shorter prefixes.
                replay = s % 2 ? mul(s, (s-1)/2) : mul(s/2, s-1);
                break;
            }
        }
        // Three incident planes, H, two tangent/adjoint planes, shot gradient.
        workspace = add(history, mul(n, reverse(action) ? 7 : action == FieldAction::jvp ? 6 : 3));
    }
};

template<class T>
struct Survey {
    const ForwardConfig& cfg;
    std::span<const detail::Stencil<T>> sources, receivers;
    std::span<const T> wavelet;
    size_t gathers;
    detail::Update<T> update;
};

// A shot owns all mutable numerical state apart from its disjoint output rows.
template<class T>
class Shot {
    const Survey<T>& survey;
    const FieldRequest<T>& request;
    const Layout& plan;
    const size_t nt, nr;
    std::vector<T> states, h, dual, history;
    T *previous{}, *current{}, *next{}, *older{}, *newer{};

    bool fixed(size_t i) const {
        const auto& p = survey.update;
        return p.wall && (i < p.nz || i >= plan.nodes-p.nz || i%p.nz == 0 || i%p.nz == p.nz-1);
    }

    void reset(const T* restart = nullptr) {
        previous = states.data();
        current = previous + plan.nodes;
        next = current + plan.nodes;
        if (restart) std::copy_n(restart, 2*plan.nodes, previous);
        else std::fill_n(previous, 2*plan.nodes, T{});
    }

    template<int Order>
    void homogeneous(const T* u, T* old) const {
        const auto& p = survey.update;
        const size_t edge = p.wall ? 1 : 0;
        int bad = 0;
        for (size_t x = edge; x < p.nx-edge; ++x)
            bad |= p.template row<Order>(x, u, old);
        if (bad) throw std::overflow_error("Nonfinite propagated field");
    }

    T denominator(size_t i) const {
        const auto& p = survey.update;
        return p.mass[i] + p.k*p.damping[i];
    }

    template<class Apply>
    void kicks(size_t shot, size_t t, Apply apply) const {
        const auto& p = survey.update;
        const auto end = survey.gathers == 1 ? survey.sources.size() : shot+1;
        const T load = p.k2 * survey.wavelet[t];
        for (size_t s = shot; s < end; ++s) {
            const auto& src = survey.sources[s];
            for (size_t j = 0; j < 4; ++j) {
                const auto i = src.indices[j];
                if (!fixed(i)) apply(i, load * src.weights[j] / p.mass[i]);
            }
        }
    }

    template<int Order>
    void incident(size_t shot, size_t t) {
        std::copy_n(previous, plan.nodes, next);
        homogeneous<Order>(current, next);
        kicks(shot, t, [&](size_t i, T kick) {
            next[i] += kick;
            if (!std::isfinite(next[i])) throw std::overflow_error("Nonfinite source");
        });
        std::swap(previous, current);
        std::swap(current, next);
        // next now holds u^(t-1), previous u^t and current u^(t+1).
    }

    void interaction(size_t shot, size_t t, const T* a, const T* b, const T* c) {
        const auto& p = survey.update;
        for (size_t i = 0; i < plan.nodes; ++i)
            h[i] = (b[i]-a[i]) - (c[i]-b[i]);
        // Outside the sponge the correction vanishes. Avoid forming
        // kick/m there, which can overflow for a finite relative action.
        kicks(shot, t, [&](size_t i, T kick) {
            if (p.damping[i] != T{}) h[i] -= p.k*p.damping[i] * (kick/p.mass[i]);
        });
    }

    void save_active(T* block, size_t row) const {
        const auto mask = request.options.active;
        size_t j = row*plan.active;
        for (size_t i = 0; i < plan.nodes; ++i)
            if (mask.empty() || mask[i]) block[j++] = h[i];
    }

    void restore_active(const T* block, size_t row) {
        const auto mask = request.options.active;
        size_t j = row*plan.active;
        for (size_t i = 0; i < plan.nodes; ++i)
            h[i] = (mask.empty() || mask[i]) ? block[j++] : T{};
    }

    void sample(const T* field, T* row) const {
        for (size_t r = 0; r < nr; ++r) {
            const auto& rec = survey.receivers[r];
            T value{};
            for (size_t j = 0; j < 4; ++j)
                value += rec.weights[j] * field[rec.indices[j]];
            row[r] = value;
        }
    }

    template<int Order>
    void forward(size_t shot, FieldResult<T>& out) {
        const auto& opt = request.options;
        const auto action = request.action;
        const size_t n = plan.nodes;
        reset();
        for (size_t t = 1; t <= plan.steps; ++t) {
            if (opt.storage == Storage::checkpoint && t > 1 && (t-1)%plan.interval == 0) {
                T* pair = history.data() + 2*n*((t-1)/plan.interval-1);
                std::copy_n(previous, n, pair);
                std::copy_n(current, n, pair+n);
            }
            incident<Order>(shot, t);
            if (action == FieldAction::jvp) {
                interaction(shot, t, next, previous, current);
                homogeneous<Order>(newer, older);
                int bad = 0;
#ifdef _OPENMP
                #pragma omp simd reduction(|:bad)
#endif
                for (size_t i = 0; i < n; ++i) {
                    older[i] += h[i]*request.input[i]/denominator(i);
                    bad |= !std::isfinite(older[i]);
                }
                if (bad) throw std::overflow_error("Nonfinite tangent field");
                std::swap(older, newer);
            } else if (reverse(action)) {
                if (opt.storage == Storage::full) {
                    std::copy_n(current, n, history.data() + (t+1)*n);
                } else if (opt.storage == Storage::selective) {
                    interaction(shot, t, next, previous, current);
                    save_active(history.data(), t-1);
                }
            }
            if (action != FieldAction::vjp)
                sample(action == FieldAction::jvp ? newer : current, out.traces.data() + (shot*nt+t)*nr);
        }
    }

    template<int Order>
    void transpose(size_t shot, size_t t, const FieldResult<T>& out) {
        // The scaled cotangent lambda = D^{-1}p obeys the homogeneous
        // recurrence, with R^T w / D injected into lambda_t before use.
        homogeneous<Order>(newer, older);
        for (size_t r = 0; r < nr; ++r) {
            const auto row = (shot*nt+t)*nr + r;
            T seed = request.input[row];
            if (request.action == FieldAction::loss_gradient) {
                const double weight = request.weights.empty() ? 1 : request.weights[row];
                // Apply W and then its transpose. Squaring W first can
                // overflow even for an exactly zero weighted residual.
                seed = T(weight * (weight * double(out.traces[row] - seed)));
            }
            const auto& rec = survey.receivers[r];
            for (size_t j = 0; j < 4; ++j) {
                const auto i = rec.indices[j];
                if (!fixed(i)) older[i] += rec.weights[j] * seed / denominator(i);
            }
        }
        std::swap(older, newer);
        for (size_t i = 0; i < plan.nodes; ++i) gradient[i] += h[i]*newer[i];
    }

    template<int Order>
    void backward(size_t shot, const FieldResult<T>& out) {
        const auto method = request.options.storage;
        const auto n = plan.nodes;
        if (method == Storage::checkpoint) {
            const size_t length = plan.interval;
            T* block = history.data();
            if (plan.active) block += 2*n*((plan.steps-1)/length);
            for (size_t end = plan.steps; end;) {
                const size_t start = (end-1)/length * length;
                reset(start ? history.data() + 2*n*(start/length-1) : nullptr);
                for (size_t t = start+1; t <= end; ++t) {
                    incident<Order>(shot, t);
                    interaction(shot, t, next, previous, current);
                    save_active(block, t-start-1);
                }
                for (size_t t = end; t > start; --t) {
                    restore_active(block, t-start-1);
                    transpose<Order>(shot, t, out);
                }
                end = start;
            }
        } else {
            for (size_t t = plan.steps; t > 0; --t) {
                if (method == Storage::full) {
                    const T* a = history.data() + (t-1)*n;
                    interaction(shot, t, a, a+n, a+2*n);
                } else if (method == Storage::selective) {
                    restore_active(history.data(), t-1);
                } else {
                    if (t != plan.steps) {
                        reset();
                        for (size_t i = 1; i <= t; ++i) incident<Order>(shot, i);
                    }
                    interaction(shot, t, next, previous, current);
                }
                transpose<Order>(shot, t, out);
            }
        }
    }

public:
    std::vector<T> gradient;

    Shot(const Survey<T>& s, const FieldRequest<T>& r, const Layout& p)
        : survey(s), request(r), plan(p), nt(s.cfg.nt), nr(s.receivers.size()),
          states(3*p.nodes), h(r.action == FieldAction::predict ? 0 : p.nodes),
          dual(2*h.size()), history(p.history), gradient(reverse(r.action) ? p.nodes : 0) {}

    template<int Order>
    void run(size_t shot, FieldResult<T>& out) {
        if (!dual.empty()) {
            std::fill(dual.begin(), dual.end(), T{});
            older = dual.data();
            newer = older+plan.nodes;
        }
        forward<Order>(shot, out);
        if (reverse(request.action)) {
            std::fill(gradient.begin(), gradient.end(), T{});
            backward<Order>(shot, out);
        }
    }
};

template<class T>
void solve(const Survey<T>& survey, const FieldRequest<T>& r, const Layout& plan,
           FieldResult<T>& out, Execution execution) {
    const size_t bytes = mul(plan.workspace, sizeof(T));
    require(!r.options.memory_bytes || bytes <= r.options.memory_bytes,
            "Memory limit cannot fit one shot workspace");
    size_t workers = 1;
#ifdef _OPENMP
    if (execution == Execution::openmp && !omp_in_parallel()) {
        const int limit = std::min({r.options.threads, omp_get_num_procs(), omp_get_thread_limit()});
        workers = std::min(survey.gathers, size_t(limit));
        if (r.options.memory_bytes) workers = std::min(workers, r.options.memory_bytes / bytes);
    }
#else
    (void)execution;
#endif
    out.stats.workspace_bytes = mul(bytes, workers);
    out.stats.history_bytes = mul(mul(plan.history, sizeof(T)), workers);
    std::vector<Shot<T>> jobs;
    jobs.reserve(workers);
    for (size_t i = 0; i < workers; ++i) jobs.emplace_back(survey, r, plan);
    for (size_t start = 0; start < survey.gathers; start += workers) {
        const auto count = std::min(workers, survey.gathers-start);
        auto run = [&](size_t i) {
            if (survey.cfg.scheme.space_order == 2) jobs[i].template run<2>(start+i, out);
            else jobs[i].template run<4>(start+i, out);
        };
#ifdef _OPENMP
        if (count > 1) {
            std::fenv_t caller{};
            if (std::fegetenv(&caller)) throw std::runtime_error("Cannot read floating-point mode");
            std::vector<std::exception_ptr> errors(count);
            int environment_error = 0;
            #pragma omp parallel num_threads(count) reduction(|:environment_error)
            {
                std::fenv_t saved{};
                const bool worker = omp_get_thread_num() != 0;
                const bool restore = worker && std::fegetenv(&saved) == 0;
                if (worker && (!restore || std::fesetenv(&caller))) environment_error = 1;
                #pragma omp master
                out.stats.workers = std::max(out.stats.workers, omp_get_num_threads());
                #pragma omp for schedule(static)
                for (size_t i = 0; i < count; ++i) {
                    try { run(i); }
                    catch (...) { errors[i] = std::current_exception(); }
                }
                if (restore && std::fesetenv(&saved)) environment_error = 1;
            }
            if (environment_error) throw std::runtime_error("Cannot restore worker rounding");
            for (const auto& error : errors) if (error) std::rethrow_exception(error);
        } else
#endif
        run(0);
        // Sum in acquisition order regardless of the runtime team size.
        for (size_t j = 0; j < count; ++j)
            for (size_t i = 0; i < out.gradient.size(); ++i)
                out.gradient[i] += jobs[j].gradient[i];
    }
}

template<class T>
void finish(const FieldRequest<T>& r, FieldResult<T>& out) {
    if (!finite<T>(out.traces) || !finite<T>(out.gradient))
        throw std::overflow_error("Nonfinite field result");
    if (!r.options.active.empty())
        for (size_t i = 0; i < out.gradient.size(); ++i)
            if (!r.options.active[i]) out.gradient[i] = T{};
    if (r.action == FieldAction::loss_gradient) {
        out.residual.resize(out.traces.size());
        for (size_t j = 0; j < out.traces.size(); ++j) {
            out.residual[j] = out.traces[j] - r.input[j];
            const double weight = r.weights.empty() ? 1 : r.weights[j];
            const double scaled = weight * out.residual[j];
            out.loss += .5 * scaled * scaled;
        }
        if (!std::isfinite(out.loss)) throw std::overflow_error("Nonfinite least-squares loss");
    }
}
}  // namespace

template<class T>
void FieldOperator<T>::check_reverse(const ForwardSolver<T>& solver, std::span<const T> mass,
                                     const ReverseOptions& options) {
    require(!solver.sources_.empty() && !solver.receivers_.empty() &&
            solver.wavelet_.size() == solver.config_.nt, "Invalid field survey");
    require(solver.execution_ == Execution::reference || solver.execution_ == Execution::openmp ||
            solver.execution_ == Execution::cuda, "Unsupported field backend");
    require(solver.execution_ != Execution::cuda || options.storage == Storage::full,
            "CUDA derivatives require full storage");
    validate(solver.config_, FieldRequest<T>{FieldAction::vjp, mass, {}, {}, options}, 0);
}

template<class T>
FieldResult<T> FieldOperator<T>::run(ForwardSolver<T>& solver, const FieldRequest<T>& r) {
    const auto& cfg = solver.config_;
    const auto& s = solver.stepper_;
    const auto [nx, nz] = cfg.scheme.grid.shape;
    const auto n = cfg.scheme.grid.shape.size();
    require(!solver.sources_.empty() && !solver.receivers_.empty() && solver.wavelet_.size() == cfg.nt,
            "Invalid field survey");
    const auto gathers = solver.gathers();
    const auto data = mul(mul(gathers, cfg.nt), solver.receivers_.size());
    validate(cfg, r, data);
    const Layout plan(n, cfg.nt-2, r.action, r.options);
    FieldResult<T> out;
    out.stats.forward_steps = mul(gathers, plan.steps);
    out.stats.interval = plan.interval;
    if (r.action != FieldAction::vjp) out.traces.resize(data);
    if (reverse(r.action)) {
        out.stats.reverse_steps = out.stats.forward_steps;
        out.stats.recomputed_steps = mul(gathers, plan.replay);
        out.gradient.resize(n);
    }
    if (solver.execution_ == Execution::cuda) {
        s.device_->differentiate(r, out);
        finish(r, out);
        return out;
    }
    require(solver.execution_ == Execution::reference || solver.execution_ == Execution::openmp,
            "Unsupported field backend");
    const Survey<T> survey{cfg, solver.sources_, solver.receivers_, solver.wavelet_, gathers,
        {nx, nz, r.mass.data(), s.damping_.data(), s.inv_dx2_, s.inv_dz2_, s.dt2_,
         T(cfg.scheme.dt), cfg.scheme.boundary == Boundary::dirichlet}};
    solve(survey, r, plan, out, solver.execution_);
    finish(r, out);
    return out;
}

template class FieldOperator<float>;
template class FieldOperator<double>;

}  // namespace wavesleuth
