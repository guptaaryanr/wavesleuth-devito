// Isolate construction, host work, stream intervals and complete shot time.
// One configuration per process. The warm-ups include module loading.
#include "device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
using namespace wavesleuth;
using Clock = std::chrono::steady_clock;
double ms(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now() - start).count();
}

template<class T>
void run(int nx, int nz, int steps, int repeats, std::string_view variant, detail::Launch launch) {
    const auto start = Clock::now();
    const auto device = cuda_status();
    if (!device.available) throw std::runtime_error(device.description);
    const double init = ms(start);
    const auto mx = nx / 2., mz = nz / 2.;
    const Shape2D shape{static_cast<std::size_t>(nx), static_cast<std::size_t>(nz)};
    const Scheme scheme{{shape, nx - 1., nz - 1.}, .25, 4, Boundary::sponge, 6, 8};
    Acquisition acq{{{mx + .25, mz - .5}}, {}};
    for (int r = 0; r < 10; ++r) acq.receivers.push_back({mx + 1.25, mz + r - 4.5});
    const ForwardConfig cfg{scheme, static_cast<std::size_t>(steps) + 2, .1875, acq};
    std::vector<T> v(shape.size(), T{1.5});
    std::fill(v.begin() + (nx / 2 + 3) * shape.nz, v.end(), T{2});
    detail::CudaProfile profile;
    const auto t0 = Clock::now();
    ForwardSolver<T> solver(cfg, variant == "selected" ? Execution::cuda : Execution::cuda_baseline);
    const auto setup = ms(t0);
    detail::CudaExperiment::measure(solver, launch, profile);
    ForwardResult<T> result;
    solver.run(v, result);
    const auto reference = result.traces;
    double energy = 0;
    for (double u : reference) energy += u*u;
    if (!std::isfinite(energy) || energy <= 0) throw std::runtime_error("Invalid trace");
    std::cout << "variant,bits,nx,nz,steps,bz,bx,repeat,init_ms,setup_ms,allocation_ms,bytes,"
                 "registers,local_bytes,shared_bytes,blocks_per_sm,upload_ms,reset_ms,steps_ms,"
                 "download_ms,wait_ms,wall_ms,gupdates_s,trace_l2\n";
    for (int r = -1; r < repeats; ++r) {
        const auto t = Clock::now();
        solver.run(v, result);
        const auto wall = ms(t);
        if (result.traces != reference) throw std::runtime_error("Trace changed");
        if (r < 0) continue;
        std::cout << std::setprecision(12) << variant << ',' << 8*sizeof(T) << ',' << nx << ','
                  << nz << ',' << steps << ',' << launch.z << ',' << launch.x << ',' << r << ','
                  << init << ',' << setup << ',' << profile.allocation_ms << ',' << profile.bytes
                  << ',' << profile.registers << ',' << profile.local_bytes << ',' << profile.shared_bytes
                  << ',' << profile.blocks_per_sm << ',' << profile.upload_ms << ',' << profile.reset_ms
                  << ',' << profile.steps_ms << ',' << profile.download_ms << ',' << profile.wait_ms
                  << ',' << wall << ',' << 1e-6 * shape.size() * steps / profile.steps_ms << ','
                  << std::sqrt(energy) << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 9) throw std::invalid_argument("Expected bits nx nz steps repeats variant bz bx");
        const int bits = std::stoi(argv[1]), nx = std::stoi(argv[2]), nz = std::stoi(argv[3]);
        const int steps = std::stoi(argv[4]), repeats = std::stoi(argv[5]);
        const std::string_view mode = argv[6];
        const int z = std::stoi(argv[7]), x = std::stoi(argv[8]);
        if (nx < 16 || nz < 16 || steps < 2 || repeats < 1 || (bits != 32 && bits != 64)
            || x < 1 || z < 1 || z > 1024 / x)
            throw std::invalid_argument("Invalid configuration");
        detail::Launch launch{static_cast<unsigned>(z), static_cast<unsigned>(x)};
        if (mode == "transposed") launch.transpose = true;
        else if (mode == "tile") launch.tile = true;
        else if (mode == "fused" || mode == "selected") launch.fuse = true;
        else if (mode != "global") throw std::invalid_argument("Invalid kernel");
        if (mode == "selected" && (x != 8 || z != 32))
            throw std::invalid_argument("The selected CUDA path uses bz=32, bx=8");
        if (bits == 32) run<float>(nx, nz, steps, repeats, mode, launch);
        else run<double>(nx, nz, steps, repeats, mode, launch);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
