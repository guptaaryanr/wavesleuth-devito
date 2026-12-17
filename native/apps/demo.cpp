#include "wavesleuth/material.hpp"

#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

int main() {
    const wavesleuth::Shape2D shape{2, 3};
    const std::array velocity{1.0F, 1.5F, 2.0F, 2.5F, 3.0F, 4.0F};
    std::vector<float> m(shape.size());
    wavesleuth::squared_slowness(shape, velocity, m);

    std::cout << "backend=native nx=" << shape.nx << " nz=" << shape.nz << '\n';
#ifdef _OPENMP
    const int threads = omp_get_max_threads();
    if (threads < 1) {
        std::cerr << "OpenMP returned an invalid thread count\n";
        return 1;
    }
    std::cout << "openmp_max_threads=" << threads << '\n';
#else
    std::cout << "openmp=disabled\n";
#endif
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10);
    std::cout << "ix iz velocity squared_slowness\n";
    for (std::size_t ix = 0; ix < shape.nx; ++ix) {
        for (std::size_t iz = 0; iz < shape.nz; ++iz) {
            const auto i = ix * shape.nz + iz;
            std::cout << ix << ' ' << iz << ' ' << velocity[i] << ' ' << m[i] << '\n';
        }
    }
}
