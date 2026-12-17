#include "objective.hpp"
#include "stencil.hpp"

#include <algorithm>
#include <cfenv>
#include <chrono>
#include <stdexcept>
#include <utility>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace wavesleuth::detail {
namespace {
using std::size_t;
using Clock = std::chrono::steady_clock;

template<class T>
class CpuEnsemble final : public Ensemble<T> {
    Survey<T> s;
    std::vector<T> mass, a, b, data;

    Update<T> update(size_t c) const {
        const auto shape = s.scheme.grid.shape;
        return {shape.nx, shape.nz, mass.data() + c * s.count, s.damping.data(),
                s.ix2, s.iz2, s.k2, T(s.scheme.dt), s.scheme.boundary == Boundary::dirichlet};
    }

    int record(size_t job, size_t t, T* field) {
        const size_t shot = job % s.gathers;
        const size_t end = s.gathers == 1 ? s.sources.size() : shot + 1;
        const T signal = s.k2 * s.wavelet[t];
        const auto p = update(job / s.gathers);
        for (size_t source = shot; source < end; ++source) {
            const auto& load = s.sources[source];
            for (size_t k = 0; k < 4; ++k) {
                const auto i = load.indices[k];
                if (p.wall && (i < p.nz || i >= s.count-p.nz || i % p.nz == 0 || i % p.nz == p.nz-1))
                    continue;
                field[i] += signal * load.weights[k] / p.mass[i];
                if (!std::isfinite(field[i])) return 1;
            }
        }
        for (size_t r = 0; r < s.nr; ++r) {
            const auto& rec = s.receivers[r];
            T value = 0;
            for (size_t k = 0; k < 4; ++k) value += rec.weights[k] * field[rec.indices[k]];
            data[(job*s.nt + t)*s.nr + r] = value;
            if (!std::isfinite(value)) return 1;
        }
        return 0;
    }

    template<int Order>
    int independent(size_t job) {
        const auto p = update(job / s.gathers);
        const size_t edge = p.wall ? 1 : 0;
        T* old = a.data() + job*s.count;
        T* curr = b.data() + job*s.count;
        int bad = 0;
        for (size_t t = 1; t+1 < s.nt; ++t) {
            for (size_t x = edge; x < p.nx - edge; ++x)
                bad |= p.template row<Order>(x, curr, old);
            bad |= record(job, t, old);
            std::swap(old, curr);
        }
        return bad;
    }

    // Team-wide loop. Spatial uses one job, hybrid distributes every
    // (job,row) pair to the same team without nested parallel regions.
    template<int Order>
    int together(size_t first, size_t jobs) {
        const size_t nx = s.scheme.grid.shape.nx;
        const size_t edge = s.scheme.boundary == Boundary::dirichlet ? 1 : 0;
        const size_t rows = nx - 2*edge;
        T *old = a.data(), *curr = b.data();
        int bad = 0;
        for (size_t t = 1; t+1 < s.nt; ++t) {
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < jobs*rows; ++i) {
                const auto job = first + i / rows;
                const auto p = update(job / s.gathers);
                bad |= p.template row<Order>(edge + i % rows, curr + job*s.count, old + job*s.count);
            }
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t j = first; j < first + jobs; ++j)
                bad |= record(j, t, old + j*s.count);
            std::swap(old, curr);
        }
        return bad;
    }

public:
    explicit CpuEnsemble(Survey<T>&& survey)
        : s(std::move(survey)), mass(s.capacity*s.count), a(s.gathers*mass.size()),
          b(a.size()), data(s.capacity*s.trace_size) {}

    void run(std::span<const Inclusion<T>> models, std::span<Scores> scores,
             std::span<const Selection> selected, std::span<T> traces, BatchStats& stats) override {
        const auto mode = s.options.strategy;
        const auto n = models.size(), jobs = n*s.gathers;
        const auto nz = s.scheme.grid.shape.nz;
        const bool second = s.scheme.space_order == 2;
        const Objective<T> objective{s.observed.data(), s.background.empty() ? nullptr : s.background.data(),
            s.options.begin, s.options.end, s.nt, s.nr, s.gathers*s.nr, s.options.normalize};
        const auto start = Clock::now();
        Clock::time_point ready, advanced;
        int bad = 0, environment_error = 0;
#ifdef _OPENMP
        int team = std::min({s.options.threads, omp_get_num_procs(), omp_get_thread_limit()});
        if (mode == Strategy::serial || omp_in_parallel()) team = 1;
        if (mode == Strategy::candidates) team = int(std::min<size_t>(team, n));
        if (mode == Strategy::shots) team = int(std::min<size_t>(team, s.gathers));
        std::fenv_t caller{};
        if (std::fegetenv(&caller)) throw std::runtime_error("Cannot read floating-point mode");
        #pragma omp parallel num_threads(team) if(team > 1) reduction(|:bad,environment_error)
#endif
        {
#ifdef _OPENMP
            std::fenv_t previous{};
            const bool worker = omp_get_thread_num() != 0;
            const bool restore = worker && std::fegetenv(&previous) == 0;
            if (worker && (!restore || std::fesetenv(&caller))) environment_error = 1;
            #pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < n*s.count; ++i) {
                const auto c = models[i / s.count];
                const auto local = i % s.count;
                const T dx = s.x[local/nz] - c.x, dz = s.z[local%nz] - c.z;
                mass[i] = dx*dx + dz*dz <= c.r2 ? c.mass : s.background_mass;
            }
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < jobs*s.count; ++i) a[i] = b[i] = T{0};
            // The two endpoint trace rows are zero from allocation and never written.
#ifdef _OPENMP
            #pragma omp single
#endif
            {
#ifdef _OPENMP
                stats.workers = std::max(stats.workers, omp_get_num_threads());
#endif
                ready = Clock::now();
            }
            if (mode == Strategy::hybrid || mode == Strategy::spatial) {
                const size_t width = mode == Strategy::hybrid ? jobs : 1;
                for (size_t j = 0; j < jobs; j += width)
                    bad |= second ? together<2>(j, width) : together<4>(j, width);
            } else {
                const bool shots = mode == Strategy::shots;
                const auto outer = shots ? s.gathers : n, inner = shots ? n : s.gathers;
#ifdef _OPENMP
                #pragma omp for schedule(static)
#endif
                for (size_t i = 0; i < outer; ++i) {
                    for (size_t j = 0; j < inner; ++j) {
                        const auto job = shots ? j*s.gathers + i : i*s.gathers + j;
                        bad |= second ? independent<2>(job) : independent<4>(job);
                    }
                }
            }
#ifdef _OPENMP
            #pragma omp single
#endif
            advanced = Clock::now();
#ifdef _OPENMP
            #pragma omp for schedule(static)
#endif
            for (size_t i = 0; i < n; ++i) {
                Terms total{};
                for (size_t channel = 0; channel < objective.channels; ++channel)
                    total.combine(objective.channel(data.data() + i*s.trace_size, channel));
                scores[i] = total.scores();
            }
#ifdef _OPENMP
            if (restore && std::fesetenv(&previous)) environment_error = 1;
#endif
        }
        if (environment_error) throw std::runtime_error("Cannot restore worker rounding");
        if (bad) throw std::overflow_error("Nonfinite population wavefield or trace");
        using Milliseconds = std::chrono::duration<double, std::milli>;
        stats.model_ms += Milliseconds(ready - start).count();
        stats.propagation_ms += Milliseconds(advanced - ready).count();
        stats.objective_ms += Milliseconds(Clock::now() - advanced).count();
        for (auto [local, destination] : selected)
            std::copy_n(data.data() + local*s.trace_size, s.trace_size,
                        traces.data() + destination*s.trace_size);
    }
};
}  // namespace

template<class T>
std::unique_ptr<Ensemble<T>> cpu_ensemble(Survey<T>&& survey) {
    return std::make_unique<CpuEnsemble<T>>(std::move(survey));
}
template std::unique_ptr<Ensemble<float>> cpu_ensemble(Survey<float>&&);
template std::unique_ptr<Ensemble<double>> cpu_ensemble(Survey<double>&&);
}  // namespace wavesleuth::detail
