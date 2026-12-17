#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace ws = wavesleuth;

template<class Real>
void demonstrate() {
    // A fast lens between two sources and a short line of receivers.
    const ws::Shape2D shape{81, 61};
    const ws::Scheme scheme{{shape, 1.0, 0.75}, 0.002, 4, ws::Boundary::sponge, 8, 12.0};
    const ws::Acquisition geometry{{{0.3, 0.15}, {0.7, 0.15}},
                                   {{0.25, 0.6}, {0.5, 0.6}, {0.75, 0.6}},
                                   ws::ShotMode::sequential};
    ws::ForwardSolver<Real> solver({scheme, 260, 15.0, geometry, true});
    std::vector<Real> speed(shape.size(), Real{1.5});
    for (std::size_t x = 0; x < shape.nx; ++x) {
        for (std::size_t z = 0; z < shape.nz; ++z) {
            if (std::hypot(static_cast<double>(x) - 45, static_cast<double>(z) - 30) <= 9) {
                speed[x * shape.nz + z] = Real{2};
            }
        }
    }
    ws::ForwardResult<Real> data;
    solver.run(speed, data);
    const auto nr = geometry.receivers.size();
    const auto nt = solver.config().nt;
    std::cout << "backend=native precision_bits=" << 8 * sizeof(Real)
              << " gathers=" << solver.gathers() << " nt=" << nt << " receivers=" << nr
              << " frames=" << data.snapshots.size() / shape.size() << '\n';
    for (std::size_t shot = 0; shot < solver.gathers(); ++shot) {
        double sum = 0;
        for (std::size_t i = 0; i < nt * nr; ++i) {
            const double sample = data.traces[shot * nt * nr + i];
            sum += sample * sample;
        }
        if (!std::isfinite(sum) || sum <= 0) throw std::runtime_error("Invalid gather");
        std::cout << "shot=" << shot << " trace_l2=" << std::setprecision(12) << std::sqrt(sum) << '\n';
    }
}

int main(int argc, char** argv) {
    try {
        if (argc == 1 || (argc == 2 && std::string_view(argv[1]) == "float")) demonstrate<float>();
        else if (argc == 2 && std::string_view(argv[1]) == "double") demonstrate<double>();
        else throw std::invalid_argument("Usage: wavesleuth_forward [float|double]");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
