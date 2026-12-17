#pragma once
#include <wavesleuth/acoustic.hpp>

#include <limits>

namespace wavesleuth {

enum class Strategy { serial, candidates, shots, spatial, hybrid, batched };
enum class Metric { l2, correlation };

struct Circle {
    double x, z, radius, velocity;
};

struct SearchOptions {
    Strategy strategy{Strategy::serial};
    std::size_t batch_size{25};
    std::size_t memory_bytes{256 * 1024 * 1024};
    int threads{1};
    std::size_t begin{}, end{std::numeric_limits<std::size_t>::max()};  // half-open
    bool normalize{false};
    std::size_t max_candidates{std::numeric_limits<std::size_t>::max()};
    double reference_radius{1}, reference_velocity{1};
    double radius_weight{}, velocity_weight{};
};

struct BatchStats {
    std::size_t requested{}, evaluated{}, unique{}, cache_hits{}, simulations{}, batches{};
    std::size_t capacity{}, workspace_bytes{}, setup_h2d{}, h2d{}, d2h{};
    int workers{1};
    double model_ms{}, propagation_ms{}, objective_ms{}, transfer_ms{};
};

template<class T>
struct Population {
    std::vector<double> l2, correlation, penalties, mismatch;
    std::vector<std::size_t> ranking;
    std::vector<T> traces;  // selected request, gather, time, receiver
    BatchStats stats;
};

// One workspace per search, including its score cache and cumulative budget.
// Inputs are copied during construction. The forward solver may then expire.
template<class T>
class CircleBatch {
public:
    CircleBatch(const ForwardSolver<T>& solver, std::span<const T> observed,
                std::span<const T> background, T background_velocity, SearchOptions options);
    ~CircleBatch();
    CircleBatch(CircleBatch&&) noexcept;
    CircleBatch& operator=(CircleBatch&&) noexcept;
    CircleBatch(const CircleBatch&) = delete;
    CircleBatch& operator=(const CircleBatch&) = delete;

    // Extract raw traces for new models only, in the order requested.
    Population<T> evaluate(std::span<const Circle> candidates, Metric metric,
                           std::span<const std::size_t> extract = {});
    Population<T> grid(std::span<const double> xs, std::span<const double> zs,
                       std::span<const double> radii, std::span<const double> velocities,
                       Metric metric);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

extern template class CircleBatch<float>;
extern template class CircleBatch<double>;

}  // namespace wavesleuth
