#include "population.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace wavesleuth {
namespace {
using std::size_t;
using detail::Scores;

void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

size_t add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::overflow_error("Population size overflow");
    return a + b;
}

size_t product(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) throw std::overflow_error("Population size overflow");
    return a * b;
}

template<class T>
std::vector<T> axis(size_t n, double extent) {
    std::vector<T> values(n);
    const double h = extent / (n - 1);
    for (size_t i = 0; i < n; ++i) values[i] = static_cast<T>(i * h);
    values.back() = static_cast<T>(extent);
    return values;
}

// Fixed decimal conversion rounds the original double directly. Scaling by
// 1e8 first can create false halfway ties. Preserve Python's signed-zero alias.
std::string key(Circle c) {
    std::string result;
    for (double x : {c.x, c.z, c.radius, c.velocity}) {
        char decimal[336];
        auto [end, ec] = std::to_chars(decimal, decimal + sizeof(decimal),
                                       x, std::chars_format::fixed, 8);
        if (ec != std::errc{}) throw std::overflow_error("Candidate key overflow");
        std::string_view token(decimal, end - decimal);
        result.append(token == "-0.00000000" ? "0.00000000" : token);
        result.push_back(',');
    }
    return result;
}

double penalty(double value, double ref, double weight) {
    if (!weight) return 0;
    const double delta = (value - ref) / std::max(1.e-12, std::abs(ref));
    return weight * (delta * delta);
}
}  // namespace

template<class T>
struct CircleBatch<T>::Impl {
    SearchOptions options;
    Grid2D grid;
    BatchStats layout;
    size_t gathers{}, trace_size{}, spent{};
    double dt{}, inv_spacing{}, stored_dt{}, stored_spacing{}, limit{};
    T peak_damping{}, background_mass{};
    std::unique_ptr<detail::Ensemble<T>> backend;
    std::map<std::string, Scores> cache;

    T mass(T v, const detail::Inclusion<T>* circle = nullptr) const {
        const T square = v * v;
        const T m = T{1} / square;
        const double physical = double(v) * dt * inv_spacing;
        const double stored = stored_dt / std::sqrt(double(m)) * stored_spacing;
        if (v > 0 && std::isfinite(square) && std::isnormal(m) && m > 0 &&
            std::isfinite(m + static_cast<T>(dt) * peak_damping) &&
            physical <= .85 && physical < limit && stored < limit) return m;
        // A sub-grid circle can miss every node. In that case the original
        // forward solver checks only the background present on the raster.
        if (circle) {
            auto nearest = [](T centre, size_t n, double extent) {
                T distance = std::numeric_limits<T>::infinity();
                for (T x : axis<T>(n, extent)) distance = std::min(distance, std::abs(x-centre));
                return distance;
            };
            const T dx = nearest(circle->x, grid.shape.nx, grid.extent_x);
            const T dz = nearest(circle->z, grid.shape.nz, grid.extent_z);
            if (dx*dx + dz*dz > circle->r2) return background_mass;
        }
        throw std::invalid_argument("Candidate speed, mass or CFL outside the supported range");
    }

    Population<T> evaluate(std::span<const Circle> candidates, Metric metric,
                           std::span<const size_t> extract, size_t requested) {
        require(metric == Metric::l2 || metric == Metric::correlation, "Unknown objective metric");
        const size_t count = std::min(candidates.size(), options.max_candidates - spent);
        Population<T> out;
        auto& stats = out.stats;
        stats = layout;
        stats.requested = requested;
        stats.evaluated = count;
        std::map<std::string, size_t> pending;
        std::vector<detail::Inclusion<T>> models;
        std::vector<size_t> index(count, SIZE_MAX);
        std::vector<Scores> values(count);
        for (size_t i = 0; i < count; ++i) {
            const auto c = candidates[i];
            require(std::isfinite(c.x) && std::isfinite(c.z) && std::isfinite(c.radius) &&
                    c.radius > 0 && c.velocity > 0 && std::isfinite(c.velocity), "Invalid circle candidate");
            auto id = key(c);
            if (const auto it = cache.find(id); it != cache.end()) {
                values[i] = it->second;
                continue;
            }
            const auto [slot, fresh] = pending.try_emplace(std::move(id), models.size());
            index[i] = slot->second;
            if (fresh) {
                const T x = T(c.x), z = T(c.z), r2 = T(c.radius * c.radius);
                require(std::isfinite(x) && std::isfinite(z) && std::isfinite(r2),
                        "Circle outside field precision");
                detail::Inclusion<T> inclusion{x, z, r2, {}};
                inclusion.mass = mass(T(c.velocity), &inclusion);
                models.push_back(inclusion);
            }
        }
        stats.unique = models.size();
        stats.cache_hits = count - stats.unique;
        stats.simulations = product(stats.unique, gathers);
        std::vector<std::vector<detail::Selection>> picks(
            models.empty() ? 0 : 1 + (models.size() - 1) / stats.capacity);
        for (size_t j = 0; j < extract.size(); ++j) {
            const size_t i = extract[j];
            require(i < count, "Trace selection exceeds evaluated population");
            const size_t slot = index[i];
            require(slot != SIZE_MAX, "Request traces on first evaluation, before score-only caching");
            picks[slot / stats.capacity].push_back({slot % stats.capacity, j});
        }
        out.traces.resize(product(extract.size(), trace_size));
        std::vector<Scores> fresh(models.size());
        for (size_t start = 0; start < models.size();) {
            const size_t n = std::min(stats.capacity, models.size() - start);
            backend->run(std::span(models).subspan(start, n), std::span(fresh).subspan(start, n),
                         picks[stats.batches++], out.traces, stats);
            start += n;
        }

        out.ranking.resize(count);
        std::iota(out.ranking.begin(), out.ranking.end(), 0);
        for (size_t i = 0; i < count; ++i) {
            const auto c = candidates[i];
            const auto scores = index[i] == SIZE_MAX ? values[i] : fresh[index[i]];
            const double prior = penalty(c.radius, options.reference_radius, options.radius_weight)
                               + penalty(c.velocity, options.reference_velocity, options.velocity_weight);
            const double score = (metric == Metric::l2 ? scores.l2 : scores.correlation) + prior;
            if (!std::isfinite(scores.l2) || !std::isfinite(scores.correlation) || !std::isfinite(score))
                throw std::overflow_error("Nonfinite candidate objective");
            out.l2.push_back(scores.l2);
            out.correlation.push_back(scores.correlation);
            out.penalties.push_back(prior);
            out.mismatch.push_back(score);
        }
        std::stable_sort(out.ranking.begin(), out.ranking.end(),
                         [&](size_t a, size_t b) { return out.mismatch[a] < out.mismatch[b]; });
        // Commit only after every chunk is valid. Failed calls spend no budget.
        for (const auto& [id, slot] : pending) cache.emplace(id, fresh[slot]);
        spent += count;
        return out;
    }
};

template<class T>
CircleBatch<T>::CircleBatch(const ForwardSolver<T>& solver, std::span<const T> observed,
                            std::span<const T> background, T speed, SearchOptions options)
    : impl_(std::make_unique<Impl>()) {
    auto& state = *impl_;
    const auto& cfg = solver.config_;
    const auto& scheme = cfg.scheme;
    const auto& grid = scheme.grid;
    const auto [nx, nz] = grid.shape;
    const auto count = grid.shape.size();
    const auto g = state.gathers = solver.gathers();
    const auto nr = solver.receivers_.size();
    const auto traces = state.trace_size = product(product(g, cfg.nt), nr);
    require(nr && g && !solver.sources_.empty() && solver.wavelet_.size() == cfg.nt, "Invalid survey");
    require(!cfg.save_wavefield, "Batch scoring requires save_wavefield=false");
    const bool gpu = options.strategy == Strategy::batched;
    const bool serial = options.strategy == Strategy::serial;
    require(gpu || serial || options.strategy == Strategy::candidates || options.strategy == Strategy::shots ||
            options.strategy == Strategy::spatial || options.strategy == Strategy::hybrid, "Unknown batch strategy");
    require(solver.execution_ == (gpu ? Execution::cuda : serial ? Execution::optimized : Execution::openmp),
            "Workload strategy and forward backend must agree");
    require(options.threads > 0 && options.batch_size && options.max_candidates, "Invalid workload size");
    if (options.end == SIZE_MAX) options.end = cfg.nt;
    require(options.begin < options.end && options.end <= cfg.nt, "Invalid time window");
    require(observed.size() == traces && (background.empty() || background.size() == traces),
            "Expected one survey of observed and optional background traces");
    for (const auto field : {observed, background})
        for (T value : field) require(std::isfinite(value), "Traces must be finite");
    for (double w : {options.radius_weight, options.velocity_weight})
        require(std::isfinite(w) && w >= 0, "Prior weights must be finite and nonnegative");
    state.options = options;
    state.grid = grid;
    const auto& s = solver.stepper_;
    const auto dx = grid.extent_x / (nx-1), dz = grid.extent_z / (nz-1);
    state.dt = scheme.dt;
    state.inv_spacing = std::sqrt(1/(dx*dx) + 1/(dz*dz));
    state.stored_dt = std::sqrt(double(s.dt2_));
    state.stored_spacing = std::hypot(std::sqrt(double(s.inv_dx2_)), std::sqrt(double(s.inv_dz2_)));
    state.limit = scheme.space_order == 2 ? 1.0 : std::sqrt(0.75);
    state.peak_damping = scheme.boundary == Boundary::sponge && scheme.sponge_width
        ? T(scheme.sponge_strength) : T{0};

    // Bound the persistent numerical workspace, never silently oversubscribe.
    const size_t fixed_values = add(add(count, add(nx, nz)), add(cfg.nt, add(traces, background.size())));
    const size_t fixed = add(product(fixed_values, sizeof(T)),
                             product(add(solver.sources_.size(), nr), sizeof(detail::Stencil<T>)));
    const size_t per_values = add(product(count, add(1, product(2, g))), traces);
    const size_t per_model = add(product(per_values, sizeof(T)), sizeof(detail::Inclusion<T>) + sizeof(Scores));
    const auto overhead = add(fixed, sizeof(int));
    require(options.memory_bytes >= add(overhead, per_model), "Memory limit cannot fit one candidate");
    auto& layout = state.layout;
    layout.capacity = std::min({options.batch_size, options.max_candidates,
                                (options.memory_bytes - overhead) / per_model});
    layout.workspace_bytes = add(overhead, product(layout.capacity, per_model));
    if (gpu) layout.setup_h2d = fixed;

    state.background_mass = state.mass(speed);
    detail::Survey<T> survey{
        scheme, g, cfg.nt, nr, count, traces, layout.capacity,
        s.inv_dx2_, s.inv_dz2_, s.dt2_, state.background_mass, options,
        axis<T>(nx, grid.extent_x), axis<T>(nz, grid.extent_z),
        s.damping_.empty() ? detail::make_damping<T>(scheme) : s.damping_, solver.wavelet_,
        solver.sources_, solver.receivers_, {observed.begin(), observed.end()},
        {background.begin(), background.end()}};
    if (gpu) {
#ifdef WAVESLEUTH_CUDA
        state.backend = detail::cuda_ensemble(survey);
#else
        throw std::invalid_argument("Rebuild with WAVESLEUTH_ENABLE_CUDA=ON");
#endif
    } else state.backend = detail::cpu_ensemble(std::move(survey));
}

template<class T>
Population<T> CircleBatch<T>::grid(std::span<const double> xs, std::span<const double> zs,
                                  std::span<const double> radii, std::span<const double> velocities,
                                  Metric metric) {
    if (!impl_) throw std::logic_error("Moved-from circle batch");
    const size_t requested = product(product(xs.size(), zs.size()), product(radii.size(), velocities.size()));
    require(requested > 0, "Grid axes cannot be empty");
    const size_t n = std::min(requested, impl_->options.max_candidates - impl_->spent);
    std::vector<Circle> models;
    models.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        auto k = i;
        const double v = velocities[k % velocities.size()];
        k /= velocities.size();
        const double r = radii[k % radii.size()];
        k /= radii.size();
        models.push_back({xs[k % xs.size()], zs[k / xs.size()], r, v});
    }
    return impl_->evaluate(models, metric, {}, requested);
}

template<class T>
Population<T> CircleBatch<T>::evaluate(std::span<const Circle> candidates, Metric metric,
                                      std::span<const size_t> extract) {
    if (!impl_) throw std::logic_error("Moved-from circle batch");
    return impl_->evaluate(candidates, metric, extract, candidates.size());
}

template<class T> CircleBatch<T>::~CircleBatch() = default;
template<class T> CircleBatch<T>::CircleBatch(CircleBatch&&) noexcept = default;
template<class T> CircleBatch<T>& CircleBatch<T>::operator=(CircleBatch&&) noexcept = default;
template class CircleBatch<float>;
template class CircleBatch<double>;

}  // namespace wavesleuth
