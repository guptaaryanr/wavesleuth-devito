#pragma once
#include "population.hpp"

#include <cmath>

#if defined(__CUDACC__)
#define WAVE_HD __host__ __device__
#else
#define WAVE_HD
#endif

namespace wavesleuth::detail {

// One channel is a time series at a fixed gather and receiver.
struct Terms {
    double obs2, sim2, residual2, dot;

    WAVE_HD void combine(Terms other) {
        obs2 += other.obs2;
        sim2 += other.sim2;
        residual2 += other.residual2;
        dot += other.dot;
    }

    WAVE_HD Scores scores() const {
        return {residual2 / (obs2 + 1.e-12), 1 - dot / (sqrt(obs2) * sqrt(sim2) + 1.e-12)};
    }
};

template<class T>
struct Objective {
    const T* obs;
    const T* background;
    std::size_t begin, end, nt, nr, channels;
    bool normalize;

    WAVE_HD Terms channel(const T* sim, std::size_t c) const {
        const auto offset = (c / nr) * nt * nr + c % nr;
        double nx = 1, ny = 1;
        if (normalize) {
            double a = 0, b = 0;
            for (auto t = begin; t < end; ++t) {
                const auto i = offset + t * nr;
                const T bg = background ? background[i] : T{0};
                const double x = obs[i] - bg, y = sim[i] - bg;
                a += x * x;
                b += y * y;
            }
            nx = fmax(sqrt(a), 1.e-12);
            ny = fmax(sqrt(b), 1.e-12);
        }
        Terms terms{};
        for (auto t = begin; t < end; ++t) {
            const auto i = offset + t * nr;
            const T bg = background ? background[i] : T{0};
            const double x = double(obs[i] - bg) / nx;
            const double y = double(sim[i] - bg) / ny;
            terms.obs2 += x * x;
            terms.sim2 += y * y;
            terms.residual2 += (x-y) * (x-y);
            terms.dot += x * y;
        }
        return terms;
    }
};

}  // namespace wavesleuth::detail
#undef WAVE_HD
