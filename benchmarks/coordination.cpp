// Isolate scheduling and cache-line contention without timing the stencil.
#include <omp.h>

#include <array>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {
constexpr int steps = 128;

template<int Stride>
double time_loop(bool persistent, int writes, int workers) {
    // Give each static iteration its own counter. Volatile forces actual
    // traffic as in a naive per-row progress or error counter.
    std::vector<unsigned> slots(Stride * workers + 16);
    volatile unsigned* counters = slots.data();
    const auto update = [=](int i) {
        for (int j = 0; j < writes; ++j)
            counters[Stride * i] = counters[Stride * i] + 1;
        return counters[Stride * i] == 0;
    };
    int failed = 0;
    unsigned sum = 0;
    const double start = omp_get_wtime();
    if (persistent) {
        #pragma omp parallel
        {
            for (int n = 0; n < steps; ++n) {
                #pragma omp for schedule(static) reduction(|:failed)
                for (int i = 0; i < workers; ++i) failed |= update(i);
                #pragma omp master
                sum += counters[0];
                #pragma omp barrier
            }
        }
    } else {
        for (int n = 0; n < steps; ++n) {
            #pragma omp parallel for schedule(static) reduction(|:failed)
            for (int i = 0; i < workers; ++i) failed |= update(i);
            sum += counters[0];
        }
    }
    const double elapsed = omp_get_wtime() - start;
    if (failed || sum != unsigned(writes * steps * (steps + 1) / 2))
        throw std::runtime_error("Invalid checksum");
    for (int i = 0; i < workers; ++i)
        if (counters[Stride * i] != unsigned(writes * steps)) throw std::runtime_error("Lost update");
    return elapsed * 1e6 / steps;
}
}  // namespace

int main() {
    int p = 0;
    #pragma omp parallel
    {
        #pragma omp master
        p = omp_get_num_threads();
    }
    if (p != omp_get_max_threads() || omp_get_dynamic()) return 1;
    std::cout << "threads,round,persistent_us,reenter_us,adjacent_us,separated_us\n";
    for (int r = -1; r < 8; ++r) {
        std::array<double, 4> times{};
        for (int j = 0; j < 4; ++j) {
            const int i = (j + r + 1) % 4;
            if (i < 2) times[i] = time_loop<16>(i == 0, 1, p);
            if (i == 2) times[i] = time_loop<1>(true, 4096, p);
            if (i == 3) times[i] = time_loop<16>(true, 4096, p);
        }
        if (r >= 0) {
            std::cout << p << ',' << r;
            for (const auto t : times) std::cout << ',' << t;
            std::cout << '\n';
        }
    }
}
