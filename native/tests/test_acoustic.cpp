#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace wavesleuth;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class Exception = std::invalid_argument, class F>
void reject(F function) {
    try {
        function();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Invalid operation was accepted");
}

ForwardConfig impulse() {
    // At n=1 the pulse is at its peak. No earlier field can contribute.
    return {{{{9, 7}, 2.0, 0.75}, 1.0 / 32, 4, Boundary::sponge, 2, 12},
            3, 48, {{{0.0625, 0.09375}}, {{0.125, 0.03125}}}, true};
}

template<class T>
void check_impulse() {
    const auto cfg = impulse();
    const auto size = cfg.scheme.grid.shape.size();
    ForwardSolver<T> solver(cfg);
    std::vector<T> velocity(size, T{1});
    velocity[1] = T{2};
    velocity[7] = T{1.5};
    ForwardResult<T> data;
    solver.run(velocity, data);
    // Source fractions (1/4,3/4), receiver fractions (1/2,1/4).
    // x stride is 7. Each injected value uses its own speed squared.
    std::vector<T> exact(size);
    const T scale = T{1} / 1024;
    exact[0] = scale * 3 / 16;
    exact[1] = scale * 9 / 16 * 4;
    exact[7] = scale / 16 * T{2.25};
    exact[8] = scale * 3 / 16;
    const T observed = (3 * exact[0] + exact[1] + 3 * exact[7] + exact[8]) / 8;
    check(data.final_wavefield == exact, "Wrong cell, mass or sponge source scale");
    check(data.traces == std::vector<T>({0, observed, 0}), "Receiver or sample offset error");
    check(data.snapshots.size() == 3 * size, "Snapshot count");
    check(std::all_of(data.snapshots.begin(), data.snapshots.begin() + 2 * size,
                      [](T value) { return value == 0; }), "Initial planes");
    check(std::equal(exact.begin(), exact.end(), data.snapshots.begin() + 2 * size),
          "Last snapshot");
    auto endpoint = cfg;
    endpoint.acquisition.sources = endpoint.acquisition.receivers = {{2, 0.75}};
    ForwardSolver<T>(endpoint).run(velocity, data);
    check(data.final_wavefield.back() == scale && data.traces[1] == scale,
          "Upper-right corner must be finite with full weight");
    data.final_wavefield.back() = 0;
    check(data.final_wavefield == std::vector<T>(size), "Corner source leaked");
}

template<class T>
void check_shots() {
    auto cfg = impulse();
    cfg.nt = 53;
    cfg.frequency = 5;
    cfg.acquisition.sources.push_back({1, 0.5});
    cfg.acquisition.receivers.push_back({0.95, 0.4});
    cfg.acquisition.mode = ShotMode::sequential;
    ForwardSolver<T> solver(cfg);
    const std::vector<T> speed(63, T{1.5});
    ForwardResult<T> seq, reused;
    solver.run(speed, seq);
    const auto n = 2 * cfg.nt;
    check(solver.gathers() == 2 && seq.traces.size() == 2 * n, "Sequential shape");
    solver.run(std::vector<T>(63, T{1}), reused);
    check(seq.traces != reused.traces, "No material sensitivity");
    const auto* storage = reused.traces.data();
    solver.run(speed, reused);
    check(reused.traces.data() == storage && reused.traces == seq.traces &&
          reused.snapshots == seq.snapshots, "Workspace or result reuse failed");
    auto single = cfg;
    single.acquisition.sources.erase(single.acquisition.sources.begin());
    ForwardSolver<T>(single).run(speed, reused);
    check(reused.final_wavefield == seq.final_wavefield && reused.snapshots == seq.snapshots &&
          std::equal(reused.traces.begin(), reused.traces.end(), seq.traces.begin() + n),
          "Saved fields must describe the last shot");
    auto shorter = single;
    shorter.nt = 49;
    ForwardSolver<T>(shorter).run(speed, reused);
    check(std::equal(reused.final_wavefield.begin(), reused.final_wavefield.end(),
                     seq.snapshots.begin() + 12 * 63), "Wrong saved plane at index 48");
    cfg.save_wavefield = false;
    cfg.acquisition.mode = ShotMode::simultaneous;
    ForwardSolver<T> together(cfg);
    together.run(speed, reused);
    check(reused.snapshots.empty() && reused.final_wavefield.empty() && reused.traces.size() == n,
          "Simultaneous shape or stale fields");
    T peak = 0, error = 0;
    for (std::size_t i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(reused.traces[i]));
        error = std::max(error, std::abs((seq.traces[i] + seq.traces[n + i]) - reused.traces[i]));
    }
    check(peak > 0 && error < 100 * std::numeric_limits<T>::epsilon() * peak,
          "Linear superposition failed");
    together.run(speed, reused, false);
    check(reused.traces.empty(), "Disabled sampling retained traces");
}

void check_stability(int order) {
    // Use the highest Dirichlet eigenmode and the exact recurrence roots.
    constexpr std::size_t n = 65;
    const double theta = std::numbers::pi * (n - 2) / (n - 1);
    const double q = std::pow(std::sin(theta / 2), 2);
    const double lambda = 8 * q * (1 + (order == 4 ? q / 3 : 0));
    const double limit = (order == 4 ? std::sqrt(0.75) : 1) / std::sqrt(2.0);
    Scheme scheme{{{n, n}, n - 1, n - 1}, 0.999 * limit, order, Boundary::dirichlet};
    const std::vector<double> speed(n * n, 1);
    WaveStepper<double> solver(scheme);
    solver.set_velocity(speed);
    std::vector<double> u0(n * n), u1(n * n);
    const double cosine = 1 - 0.5 * lambda * scheme.dt * scheme.dt;
    for (std::size_t i = 1; i < n - 1; ++i) {
        for (std::size_t j = 1; j < n - 1; ++j) {
            u0[i * n + j] = std::sin(i * theta) * std::sin(j * theta);
            u1[i * n + j] = u0[i * n + j] * cosine;
        }
    }
    solver.reset(u0, u1);
    double worst = 0;
    for (int step = 2; step <= 400; ++step) {
        solver.advance();
        const double centre = solver.current()[n * n / 2];
        const double expected = std::cos(step * std::acos(cosine));
        worst = std::max(worst, std::abs(centre - expected));
    }
    check(worst < 1e-10, "High-frequency mode lost accuracy below CFL");
    scheme.dt = 1.01 * limit;
    const double b = lambda * scheme.dt * scheme.dt / 2 - 1;
    const double growth = b + std::sqrt(b * b - 1);
    check(growth > 1, "Control mode should grow");
    reject([&] { WaveStepper<double>(scheme).set_velocity(speed); });
    std::cout << "order=" << order << " near_limit_max_error=" << worst
              << " predicted_unstable_factor_per_step=" << growth << '\n';
}

void check_invalid_inputs() {
    static_assert(!std::is_copy_constructible_v<ForwardSolver<float>>);
    static_assert(std::is_nothrow_move_constructible_v<ForwardSolver<float>>);
    auto bad = [](auto change) {
        auto cfg = impulse();
        change(cfg);
        reject([&] { ForwardSolver<float> solver(cfg); });
    };
    bad([](auto& c) { c.scheme.grid.shape.nz = 4; });
    bad([](auto& c) { c.scheme.grid.extent_x = -1; });
    bad([](auto& c) { c.scheme.grid.extent_z = 0; });
    bad([](auto& c) { c.scheme.space_order = 6; });
    bad([](auto& c) { c.scheme.dt = std::numeric_limits<double>::infinity(); });
    bad([](auto& c) { c.scheme.dt = 1e-30; });
    // This dt squared rounds up by 56% in float32, moving C from 0.832 to 1.038.
    reject([] { WaveStepper<float> wave({{{17, 17}, 8.16e-5, 8.16e-5}, 3e-23, 4}); });
    bad([](auto& c) { c.scheme.grid.extent_x = 1e21; });
    bad([](auto& c) { c.scheme.sponge_strength = -1; });
    bad([](auto& c) { c.nt = 2; });
    bad([](auto& c) { c.frequency = 0; });
    bad([](auto& c) { c.acquisition.sources.clear(); });
    bad([](auto& c) { c.acquisition.receivers.clear(); });
    bad([](auto& c) { c.acquisition.sources[0].x = 2.1; });
    bad([](auto& c) { c.acquisition.receivers[0].z = std::numeric_limits<double>::quiet_NaN(); });
    auto cfg = impulse();
    cfg.nt = std::numeric_limits<std::size_t>::max();
    cfg.acquisition.receivers.push_back({0, 0});
    reject<std::overflow_error>([&] { ForwardSolver<float> solver(cfg); });

    WaveStepper<double> stepper(impulse().scheme);
    reject<std::logic_error>([&] { stepper.advance(); });
    std::vector<double> v(63, 1.5);
    stepper.set_velocity(v);
    auto wrong = std::span(v).first(62);
    reject([&] { stepper.set_velocity(wrong); });
    reject([&] { stepper.reset(wrong, v); });
    reject([&] { stepper.advance(wrong); });
    v.back() = -1;
    reject([&] { stepper.set_velocity(v); });
    v.back() = std::numeric_limits<double>::quiet_NaN();
    reject([&] { stepper.advance(v); });
    reject([&] { stepper.reset(v, {}); });
    stepper.advance();
    check(stepper.current().back() == 0, "Invalid input corrupted prior state");
    auto moved = std::move(stepper);
    moved.advance();
    reject<std::logic_error>([&] { stepper.advance(); });

    WaveStepper<double> wall({{{9, 7}, 2, 0.75}, 0.01, 2, Boundary::dirichlet});
    v.back() = 1;
    wall.set_velocity(v);
    reject([&] { wall.reset(v, {}); });
    // 3-4-5 spacing makes the order-two equality case exact.
    WaveStepper<double> at_limit({{{7, 5}, 2, 1}, 0.2, 2});
    reject([&] { at_limit.set_velocity(std::vector<double>(35, 1)); });
}

}  // namespace

int main() {
    try {
        check_impulse<float>();
        check_impulse<double>();
        check_shots<float>();
        check_shots<double>();
        check_stability(2);
        check_stability(4);
        check_invalid_inputs();
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
