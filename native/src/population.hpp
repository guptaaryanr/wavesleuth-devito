#pragma once
#include <wavesleuth/batch.hpp>

namespace wavesleuth::detail {

template<class T>
struct Inclusion {
    T x, z, r2, mass;
};

struct Scores {
    double l2, correlation;
};

struct Selection {
    std::size_t local, destination;
};

template<class T>
struct Survey {
    Scheme scheme;
    std::size_t gathers, nt, nr, count, trace_size, capacity;
    T ix2, iz2, k2, background_mass;
    SearchOptions options;
    std::vector<T> x, z, damping, wavelet;
    std::vector<Stencil<T>> sources, receivers;
    std::vector<T> observed, background;
};

template<class T>
struct Ensemble {
    virtual ~Ensemble() = default;
    virtual void run(std::span<const Inclusion<T>> models, std::span<Scores> scores,
                     std::span<const Selection> selected, std::span<T> traces, BatchStats& stats) = 0;
};

template<class T> std::unique_ptr<Ensemble<T>> cpu_ensemble(Survey<T>&& survey);
template<class T> std::unique_ptr<Ensemble<T>> cuda_ensemble(const Survey<T>& survey);
template<class T> std::vector<T> make_damping(Scheme scheme);

}  // namespace wavesleuth::detail
