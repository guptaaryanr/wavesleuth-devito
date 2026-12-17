#include <wavesleuth/acoustic.hpp>
#include "device.hpp"

#ifdef _OPENMP
#include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {
using namespace wavesleuth;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class Error, class F>
void expect(F operation) {
    try {
        operation();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("Missing solver exception");
}

// Independent high-frequency Dirichlet mode, including the two starting planes.
template<class T>
void stability(Execution execution, int order, bool quick) {
    constexpr std::size_t n = 65;
    const double angle = 63 * std::numbers::pi / 64;
    const double q = std::pow(std::sin(angle / 2), 2);
    const double lambda = 8 * q * (order == 4 ? 1 + q / 3 : 1);
    const double limit = (order == 4 ? std::sqrt(0.75) : 1) / std::sqrt(2.0);
    const double dt = 0.999 * limit;
    const double theta = std::acos(1 - dt * dt * lambda / 2);
    WaveStepper<T> stepper({{{n, n}, 64, 64}, dt, order, Boundary::dirichlet}, execution);
    std::vector<T> model(n * n, 1), u0(n * n), u1(n * n);
    std::vector<double> mode(n * n);
    for (std::size_t i = 1; i < n - 1; ++i) {
        for (std::size_t j = 1; j < n - 1; ++j) {
            const auto p = i * n + j;
            mode[p] = std::sin(i * angle) * std::sin(j * angle);
            u0[p] = static_cast<T>(mode[p]);
            u1[p] = static_cast<T>(mode[p] * std::cos(theta));
        }
    }
    stepper.set_velocity(model);
    stepper.reset(u1, u0);
    stepper.reset(stepper.current(), stepper.previous());
    auto wave = std::move(stepper);
    // A failed replacement must leave both time levels and the original model live.
    model.back() = static_cast<T>(1.01 / 0.999);
    expect<std::invalid_argument>([&] { wave.set_velocity(model); });
    model.back() = std::numeric_limits<T>::quiet_NaN();
    expect<std::invalid_argument>([&] { wave.advance(model); });
    double maximum = 0;
    for (int k = 2; k <= (quick ? 5 : 400); ++k) {
        wave.advance();
        const auto u = wave.current();
        const double amplitude = std::cos(k * theta);
        check(u.size() == mode.size(), "Incorrect stepper shape");
        for (std::size_t p = 0; p < u.size(); ++p) {
            check(std::isfinite(u[p]), "Nonfinite high-frequency field");
            maximum = std::max(maximum, std::abs(u[p] - mode[p] * amplitude));
        }
    }
    std::cout << "order=" << order << " near_limit_max=" << maximum << '\n';
    check(maximum < (std::is_same_v<T, float> ? 0.005 : 1e-10), "Near-CFL mode mismatch");

    std::fill(u0.begin(), u0.end(), T{0});
    u0[n * n / 2] = std::numeric_limits<T>::max();
    wave.reset({}, u0);
    expect<std::overflow_error>([&] { wave.advance(); });
    wave.reset();
    wave.advance();
    const auto recovered = wave.current();
    check(std::all_of(recovered.begin(), recovered.end(), [](T v) { return v == 0; }),
          "Device state survived a reset after overflow");
}

// Definitions and predeclared thresholds in docs/phase3/verification.md.
struct Errors {
    double relative{}, peak{}, absolute{};
    std::size_t changed{};

    template<class T>
    void compare(const std::vector<T>& reference, const std::vector<T>& actual, std::size_t nt) {
        check(reference.size() == actual.size(), "Incorrect array size");
        double sum = 0, scale = 0, err = 0, maximum = 0;
        for (std::size_t i = 0; i < reference.size(); ++i) {
            const double u = reference[i], diff = actual[i] - u;
            check(std::isfinite(diff), "Nonfinite comparison");
            sum += u * u;
            scale = std::max(scale, std::abs(u));
            err += diff * diff;
            maximum = std::max(maximum, std::abs(diff));
            changed += diff != 0;
        }
        const double bound = 4 * std::max<std::size_t>(16, nt - 2) * std::numeric_limits<T>::epsilon();
        if (sum > 0) relative = std::max(relative, std::sqrt(err / sum));
        if (scale > 0) peak = std::max(peak, maximum / scale);
        absolute = std::max(absolute, maximum);
        if (err > bound * bound * sum || maximum > 2 * bound * scale) {
            std::cerr << "error_norm=" << std::sqrt(err) << " reference_norm=" << std::sqrt(sum)
                      << " absolute_max=" << maximum << " reference_peak=" << scale << '\n';
            throw std::runtime_error("CUDA comparison exceeded tolerance");
        }
    }

    void report(const char* name) const {
        std::cout << ' ' << name << " relative_L2=" << relative << " relative_peak=" << peak
                  << " max_absolute=" << absolute << " changed=" << changed << '\n';
    }
};

struct Comparisons {
    Errors traces, final, snapshots;
    int cases{};

    template<class T>
    void compare(const ForwardResult<T>& a, const ForwardResult<T>& b, std::size_t nt) {
        traces.compare(a.traces, b.traces, nt);
        final.compare(a.final_wavefield, b.final_wavefield, nt);
        snapshots.compare(a.snapshots, b.snapshots, nt);
        ++cases;
    }

    void report(const char* name) const {
        std::cout << "against=" << name << " cases=" << cases << '\n';
        traces.report("traces");
        final.report("final");
        snapshots.report("snapshots");
    }
};

template<class T>
void identical(const ForwardResult<T>& a, const ForwardResult<T>& b) {
    const auto same = [](const auto& x, const auto& y) {
        return x.size() == y.size() &&
               (x.empty() || std::memcmp(x.data(), y.data(), x.size() * sizeof(T)) == 0);
    };
    check(same(a.traces, b.traces) && same(a.final_wavefield, b.final_wavefield) &&
          same(a.snapshots, b.snapshots), "CUDA replay changed output bytes");
}

template<class T>
void reuse(ForwardSolver<T>& solver, const std::vector<T>& model, const ForwardResult<T>& first) {
    ForwardResult<T> result;
    std::vector<T> other(model.size(), T{0.75});
    solver.run(other, result);
    check(result.traces != first.traces, "Missing material sensitivity");
    other.back() = 0;
    expect<std::invalid_argument>([&] { solver.run(other, result); });
    result.traces = model;
    solver.run(result.traces, result);
    identical(first, result);
    auto moved = std::move(solver);
    expect<std::logic_error>([&] { solver.run(model, result); });
    solver = std::move(moved);
    result.final_wavefield = model;
    solver.run(result.final_wavefield, result, false);
    check(result.traces.empty(), "Traces left over after disabling sampling");
    result.traces = first.traces;
    identical(first, result);
    solver.run(model, result);
    identical(first, result);
}

enum class Variant { ordinary, dense, decimal };

struct Trial {
    Shape2D shape;
    std::size_t nt;
    ShotMode shots;
    bool save;
    Variant variant{Variant::ordinary};
};

ForwardConfig configuration(Trial trial, int order, Boundary boundary) {
    // Power-of-two factors can hide differences from fused multiplication.
    const bool decimal = trial.variant == Variant::decimal;
    const double dx = decimal ? 0.031 : 1.0 / 32;
    const double dz = decimal ? 0.047 : 3.0 / 64;
    const double dt = decimal ? 0.008 : 1.0 / 128;
    const double lx = (trial.shape.nx - 1) * dx, lz = (trial.shape.nz - 1) * dz;
    const Scheme scheme{{trial.shape, lx, lz}, dt, order, boundary, 13, 17.5};
    const Point a{1.25 * dx, 1.75 * dz}, b{lx - 0.5 * dx, lz - 0.25 * dz};
    Acquisition acq{{a, {lx, lz}, a, b, {1.5 * dx, 1.25 * dz}},
                    {{0, 0}, a, b, {lx, lz}, a, {lx * 0.5, lz * 0.5}}, trial.shots};
    if (trial.variant == Variant::dense) {
        for (int i = 0; i < 257; ++i) {
            acq.receivers.push_back({lx * i / 256, lz * ((71 * i) % 257) / 256});
            acq.sources.push_back({dx * (1.25 + (i % 5) / 10.0), 1.5 * dz});
        }
    }
    return {scheme, trial.nt, trial.nt == 3 ? 1.5 / dt : 18, std::move(acq), trial.save};
}

// The benchmark hook selects a kernel. The solver borrows the profile until destruction.
template<class T>
ForwardResult<T> experiment(const ForwardConfig& cfg, const std::vector<T>& model,
                            detail::Launch launch) {
    detail::CudaProfile profile;
    ForwardSolver<T> solver(cfg, Execution::cuda_baseline);
    detail::CudaExperiment::measure(solver, launch, profile);
    ForwardResult<T> result;
    solver.run(model, result);
    return result;
}

template<class T>
void check_grid_stride(int order, Comparisons& errors) {
    // Block rows 0 and 1 must each load a second tile after the 65,535-row cap.
    const Scheme scheme{{{65537, 5}, 65536, 4}, 0.25, order, Boundary::zero_exterior};
    const ForwardConfig cfg{scheme, 4, 6, {{{65535, 2}}, {{65536, 2}}}, false};
    const std::vector<T> model(scheme.grid.shape.size(), T{1});
    ForwardResult<T> reference;
    ForwardSolver<T>(cfg).run(model, reference);
    const auto gpu = experiment(cfg, model, {32, 1, false, true, false});
    errors.compare(reference, gpu, cfg.nt);
    // The peak kick at row 65535 is k². Only a stencil update can reach row 65536.
    const double expected = (order == 2 ? 1.0 : 4.0 / 3) / 256;
    check(gpu.traces.at(1) == 0 &&
          std::abs(gpu.traces.at(2) - expected) <= 8 * std::numeric_limits<T>::epsilon() * expected,
          "Tiled grid stride missed the final row");
}

template<class T>
void overflow(Execution execution) {
    // The two Phase 2 controls overflow on injection and on the following update.
    const double dt = std::sqrt(static_cast<double>(std::numeric_limits<T>::max())) / 16;
    const Scheme scheme{{{9, 9}, 48 * dt, 48 * dt}, dt, 2};
    for (std::size_t count : {128, 80}) {
        const std::size_t nt = count == 128 ? 3 : 4;
        Acquisition sources{std::vector<Point>(count, {24 * dt, 24 * dt}), {{0, 0}}};
        ForwardSolver<T> solver({scheme, nt, 1.5 / dt, sources, true}, execution);
        const std::vector<T> safe(81, T{0.5}), large(81, T{1.5});
        ForwardResult<T> expected, result;
        solver.run(safe, expected);
        const T centre = expected.final_wavefield.at(40);
        check(centre > 0 && std::isfinite(centre), "Invalid overflow control");
        expect<std::overflow_error>([&] { solver.run(large, result); });
        solver.run(safe, result);
        identical(expected, result);
    }
}

template<class T>
void suite(Execution execution, bool quick) {
    std::cout << "execution=" << (execution == Execution::cuda ? "cuda" : "cuda-baseline")
              << " precision=" << sizeof(T) * 8 << '\n';
    using enum ShotMode;
    const Trial trials[] = {
        {{5, 5}, 3, simultaneous, true}, {{5, 35}, 29, sequential, true},
        {{37, 5}, 26, sequential, false}, {{31, 33}, 46, simultaneous, true, Variant::dense},
        {{32, 64}, 71, sequential, true}, {{65, 67}, 97, simultaneous, false},
        {{32, 64}, 71, sequential, true, Variant::decimal},
    };
    Comparisons serial, decimal, tiled, transposed, fused, tall;
#ifdef _OPENMP
    Comparisons threaded;
#endif
    for (int order : {2, 4}) {
        stability<T>(execution, order, quick);
        if (execution == Execution::cuda_baseline) check_grid_stride<T>(order, tall);
        for (auto boundary : {Boundary::zero_exterior, Boundary::dirichlet, Boundary::sponge}) {
            for (auto trial : trials) {
                if (quick) trial.nt = std::min<std::size_t>(trial.nt, 5);
                const auto cfg = configuration(trial, order, boundary);
                std::vector<T> model(trial.shape.size());
                for (std::size_t i = 0; i < model.size(); ++i) {
                    model[i] = static_cast<T>(1.25 + (i % 17) / 20.0);
                }
                const auto original = model;
                try {
                    ForwardResult<T> reference, gpu;
                    ForwardSolver<T>(cfg).run(model, reference);
                    ForwardSolver<T> device(cfg, execution);
                    device.run(model, gpu);
                    serial.compare(reference, gpu, cfg.nt);
                    if (trial.variant == Variant::decimal) decimal.compare(reference, gpu, cfg.nt);
                    if (execution == Execution::cuda_baseline && trial.variant == Variant::dense) {
                        const auto compare_launch = [&](detail::Launch launch, Comparisons& errors) {
                            errors.compare(reference, experiment(cfg, model, launch), cfg.nt);
                        };
                        compare_launch({32, 8, false, true, false}, tiled);
                        compare_launch({32, 8, true, false, false}, transposed);
                        compare_launch({32, 8, false, false, true}, fused);
                    }
#ifdef _OPENMP
                    ForwardSolver<T>(cfg, Execution::openmp).run(model, reference);
                    threaded.compare(reference, gpu, cfg.nt);
#endif
                    if (trial.variant == Variant::dense) reuse(device, model, gpu);
                    check(model == original, "Borrowed velocity was modified");
                } catch (...) {
                    std::cerr << "grid=" << trial.shape.nx << 'x' << trial.shape.nz
                              << " order=" << order << " boundary=" << static_cast<int>(boundary) << '\n';
                    throw;
                }
            }
        }
    }
    serial.report("reference");
    decimal.report("reference_decimal_subset");
    if (execution == Execution::cuda_baseline) {
        tiled.report("reference_tiled");
        transposed.report("reference_transposed");
        fused.report("reference_fused");
        tall.report("reference_grid_stride");
    }
#ifdef _OPENMP
    threaded.report("openmp");
#endif
    overflow<T>(execution);
}
}  // namespace

int main(int argc, char** argv) {
    try {
        const std::string_view option = argc > 1 ? argv[1] : "";
        const bool quick = option == "--quick";
        check(argc == 1 || (argc == 2 && (quick || option == "cuda-baseline" || option == "cuda")),
              "Expected --quick, cuda-baseline or cuda");
        if (!cuda_available()) return 77;
#ifdef _OPENMP
        omp_set_dynamic(0);
        omp_set_num_threads(2);
#endif
        std::cout << std::setprecision(10) << "quick=" << quick << '\n';
        for (auto execution : {Execution::cuda_baseline, Execution::cuda}) {
            if (option == "cuda-baseline" && execution != Execution::cuda_baseline) continue;
            if (option == "cuda" && execution != Execution::cuda) continue;
            suite<float>(execution, quick);
            suite<double>(execution, quick);
        }
    } catch (const std::exception& e) {
        std::cerr << "CUDA verification failed. " << e.what() << '\n';
        return 1;
    }
}
