// Native checks for gather accumulation, reverse history and replay boundaries.
#include <wavesleuth/adjoint.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace wavesleuth;

void check(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

template<class F> void rejects(F call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid reverse plan accepted");
}

template<class T>
double dot(const std::vector<T>& a, const std::vector<T>& b) {
    check(a.size() == b.size(), "Unexpected inner product shape");
    double value = 0;
    for (std::size_t i = 0; i < a.size(); ++i) value += double(a[i])*b[i];
    return value;
}

template<class T>
void exercise(Execution path, std::size_t nt, int order) {
    const Scheme scheme{{{13, 17}, 1.5, 2}, .025, order, Boundary::sponge, 3, 7};
    const Acquisition survey{{{0, 0}, {.25, .375}, {.51, .83}},
                             {{0, 0}, {.25, .375}, {.25, .375}, {.53, .84}}, ShotMode::sequential};
    const ForwardConfig cfg{scheme, nt, 6.25, survey};
    ForwardSolver<T> solver(cfg, path);
    const auto n = scheme.grid.shape.size();
    const auto steps = nt-2;
    const auto rows = solver.gathers() * nt * survey.receivers.size();
    std::vector<T> mass(n), perturbation(n), seed(rows);
    std::vector<std::uint8_t> mask(n);
    for (std::size_t i = 0; i < n; ++i) {
        mass[i] = T(.3 + .04*std::sin(.2*i));
        mask[i] = i%4 == 0;
        perturbation[i] = mask[i] ? T(std::cos(.3*i)) : T{0};
    }
    for (std::size_t j = 0; j < rows; ++j) seed[j] = T(.1*std::cos(.2*j));
    using Op = FieldOperator<T>;
    FieldRequest<T> request{FieldAction::loss_gradient, mass, seed};
    request.options.active = mask;
    const auto base = Op::run(solver, request);
    if constexpr (sizeof(T) == sizeof(double)) {
        const std::vector<T> weights(rows, 1.e200);
        const auto exact = Op::run(solver, {FieldAction::loss_gradient, mass, base.traces, weights});
        check(exact.loss == 0 && dot(exact.gradient, exact.gradient) == 0,
              "An exact fit must give zero loss and gradient for finite weights");
    }
    check(base.stats.forward_steps == 3*steps && base.stats.reverse_steps == 3*steps &&
          !base.stats.recomputed_steps && base.stats.workers == 1, "Incorrect shot accounting");
    check(base.gradient.size() == n && base.traces.size() == rows && base.residual.size() == rows,
          "Incorrect field result shape");
    check(base.loss > 0 && std::abs(base.loss - .5*dot(base.residual, base.residual)) < 1.e-12,
          "Incorrect objective");
    for (std::size_t i = 0; i < n; ++i)
        if (!mask[i]) check(base.gradient[i] == T{}, "Fixed gradient cell changed");
    const auto tangent = Op::run(solver, {FieldAction::jvp, mass, perturbation});
    const auto a = dot(tangent.traces, base.residual), b = dot(perturbation, base.gradient);
    const auto scale = std::sqrt(dot(tangent.traces, tangent.traces)*dot(base.residual, base.residual));
    check(scale > 0 && std::abs(a-b) <= (sizeof(T)==4 ? 2.e-5 : 1.e-12)*scale, "Adjoint identity failed");
    const auto bytes = base.stats.workspace_bytes;
    check(bytes > 0, "Missing workspace accounting");
    request.options.memory_bytes = bytes-1;
    rejects([&] { Op::run(solver, request); });
    request.options.memory_bytes = bytes;
    request.options.threads = 3;
    const auto one = Op::run(solver, request);
    check(one.stats.workers == 1 && one.gradient == base.gradient, "One-shot cap changed gradient");
    if (path == Execution::cuda) {
        request.options.storage = Storage::checkpoint;
        rejects([&] { Op::run(solver, request); });
        return;
    }

    check(base.stats.history_bytes == nt*n*sizeof(T), "Full storage must keep both initial states");
    request.options.memory_bytes = bytes*2;
    const auto two = Op::run(solver, request);
    check(two.stats.workers <= 2 && two.stats.workspace_bytes <= bytes*2 &&
          two.gradient == base.gradient && two.traces == base.traces, "Shot blocks changed results");
    request.options.memory_bytes = 0;
    const auto active = std::size_t(std::count(mask.begin(), mask.end(), 1));
    for (auto method : {Storage::selective, Storage::checkpoint, Storage::recompute}) {
        request.options.storage = method;
        for (auto length : std::array<std::size_t, 4>{0, 1, std::min<std::size_t>(7, steps), steps}) {
            if (method != Storage::checkpoint && length) continue;
            request.options.interval = length;
            const auto result = Op::run(solver, request);
            const auto& s = result.stats;
            check(result.gradient == base.gradient && result.loss == base.loss &&
                  result.traces == base.traces, "Replay changed the discrete problem");
            std::size_t replay = 0, saved = 0;
            if (method == Storage::selective) saved = steps*active;
            if (method == Storage::recompute) replay = steps*(steps-1)/2;
            if (method == Storage::checkpoint) {
                replay = steps;
                auto count = [&](std::size_t k) { return 2*n*((steps-1)/k) + k*active; };
                check(s.interval >= 1 && s.interval <= steps, "Invalid interval");
                saved = count(s.interval);
                if (!length)
                    for (std::size_t k = 1; k <= steps; ++k)
                        check(saved <= count(k), "Automatic checkpoint interval is suboptimal");
                else check(s.interval == length, "Explicit interval ignored");
            }
            check(s.recomputed_steps == 3*replay && s.workspace_bytes >= s.history_bytes,
                  "Replay count or workspace incorrect");
            const auto slots = (s.workspace_bytes-s.history_bytes)/(7*n*sizeof(T));
            check(slots >= 1 && slots <= 3 && s.history_bytes == slots*saved*sizeof(T),
                  "Incorrect storage accounting");
        }
    }
    request.options.interval = nt;
    rejects([&] { Op::run(solver, request); });
    request.options.storage = Storage::checkpoint;
    rejects([&] { Op::run(solver, request); });
}

void tangent_range(Execution path) {
    using Op = FieldOperator<double>;
    ForwardConfig cfg{{{{5, 5}, 4, 4}, .25, 2}, 3, 6., {{{0, 0}}, {{4, 4}}}};
    ForwardSolver<double> solver(cfg, path);
    const std::vector<double> mass(25, .16), huge(25, std::numeric_limits<double>::max());
    // The source node overflows on the last update, outside receiver support.
    bool rejected = false;
    try { Op::run(solver, {FieldAction::jvp, mass, huge}); }
    catch (const std::overflow_error&) { rejected = true; }
    check(rejected, "Undetected tangent overflow away from receivers");

    // At the pulse peak, a relative perturbation of an undamped source
    // gives J(m)m = -F(m), even if the unscaled derivative exceeds FP64.
    cfg.scheme.grid = {{5, 5}, 4.e90, 4.e90};
    cfg.acquisition.receivers = {{0, 0}};
    ForwardSolver<double> scaled(cfg, path);
    const std::vector<double> tiny(25, 1.e-170);
    const auto result = Op::run(scaled, {FieldAction::jvp, tiny, tiny});
    check(std::abs(result.traces.at(1)*tiny.front() + .0625) < 1.e-15, "Wrong relative tangent");
}

void run(Execution path) {
    tangent_range(path);
    for (int order : {2, 4}) {
        for (auto nt : {3, 4, 39}) {
            exercise<float>(path, nt, order);
            exercise<double>(path, nt, order);
        }
    }
}
}  // namespace

int main(int argc, char**) {
    try {
        if (argc == 2) {
            if (!cuda_available()) return 77;
            run(Execution::cuda);
        } else {
            run(Execution::reference);
#ifdef _OPENMP
            run(Execution::openmp);
#endif
        }
        std::cout << "Adjoint and shot storage checks passed\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
