// Independent grid refinement, phase and energy checks for the selected stepper.
// Test design and acceptance limits are in docs/phase1/modes.md.
#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using std::numbers::pi;
using wavesleuth::Boundary;
using wavesleuth::Execution;
using wavesleuth::Grid2D;
using wavesleuth::Scheme;
using wavesleuth::WaveStepper;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

double square(double x) { return x * x; }

Grid2D rectangle(std::size_t scale) {
    return {{12 * scale + 1, 10 * scale + 1}, 1.2, 0.8};
}

double dx(Grid2D g) { return g.extent_x / (g.shape.nx - 1); }
double dz(Grid2D g) { return g.extent_z / (g.shape.nz - 1); }

// Return the exact continuous or semi-discrete squared frequency at unit speed.
double eigenvalue(Grid2D g, int mx, int mz, int order = 0) {
    const auto term = [order](double k, double h) {
        if (order == 0) return square(k);
        const double q = square(std::sin(k * h / 2));
        return 4 * q * (order == 4 ? 1 + q / 3 : 1) / square(h);
    };
    return term(mx * pi / g.extent_x, dx(g)) + term(mz * pi / g.extent_z, dz(g));
}

std::vector<double> sine(Grid2D g, int mx, int mz) {
    std::vector<double> values(g.shape.size());  // exact zero walls
    const auto [nx, nz] = g.shape;
    for (std::size_t i = 1; i + 1 < nx; ++i) {
        for (std::size_t j = 1; j + 1 < nz; ++j) {
            values[i * nz + j] = std::sin(mx * pi * i / (nx - 1)) * std::sin(mz * pi * j / (nz - 1));
        }
    }
    return values;
}

template<class Real>
void initialise(WaveStepper<Real>& wave, const std::vector<double>& phi, double first) {
    std::vector<Real> u0(phi.begin(), phi.end()), u1(phi.size());
    for (std::size_t i = 0; i < phi.size(); ++i) u1[i] = static_cast<Real>(phi[i] * first);
    wave.reset(u0, u1);
}

struct Error {
    double absolute, relative, maximum;
};

template<class Real>
Error error(Grid2D g, std::span<const Real> u, const std::vector<double>& phi, double amplitude) {
    double residual = 0, norm = 0, maximum = 0;
    for (std::size_t i = 0; i < u.size(); ++i) {
        const double exact = phi[i] * amplitude;
        const double delta = u[i] - exact;
        residual += square(delta);
        norm += square(exact);
        maximum = std::max(maximum, std::abs(delta));
    }
    return {std::sqrt(dx(g) * dz(g) * residual), std::sqrt(residual / norm), maximum};
}

// K applied to the constant plane under zero extension. Each axis contributes
// only the weights of neighbours missing outside its two endpoints.
double missing_weight(std::size_t distance, int order) {
    if (distance == 0) return order == 2 ? 1 : 1.25;
    if (distance == 1 && order == 4) return -1.0 / 12;
    return 0;
}

double speed(Grid2D g, std::size_t i, std::size_t j) {
    return 1 + 0.1 * std::cos(2 * pi * i / (g.shape.nx - 1)) * std::cos(pi * j / (g.shape.nz - 1));
}

double loss_coefficient(std::size_t distance) {
    return 5 * square(std::max(0.0, 1 - distance / 3.0));
}

template<class Real>
Error manufactured(Grid2D g, int order, int steps, bool loss, Execution execution) {
    const double dt = 0.15 / steps;
    const auto [nx, nz] = g.shape;
    WaveStepper<Real> wave({g, dt, order, loss ? Boundary::sponge : Boundary::dirichlet, 3, 5},
                           execution);
    const auto phi = loss ? std::vector<double>(g.shape.size(), 1) : sine(g, 4, 2);
    const auto f = [](double t) { return 1 + t + 20 * t * t; };
    const double lambda = eigenvalue(g, 4, 2);
    std::vector<Real> velocity(phi.size()), forcing(phi.size());
    std::vector<double> inertia(phi.size()), damping(phi.size()), stiffness(phi.size());
    for (std::size_t i = 0; i < nx; ++i) {
        for (std::size_t j = 0; j < nz; ++j) {
            const auto p = i * nz + j;
            const double c = speed(g, i, j);
            velocity[p] = static_cast<Real>(c);
            inertia[p] = 40 * phi[p] / square(c);
            stiffness[p] = lambda * phi[p];
            if (loss) {
                const auto x = std::min(i, nx - 1 - i), z = std::min(j, nz - 1 - j);
                damping[p] = loss_coefficient(std::min(x, z));
                stiffness[p] = missing_weight(x, order) / square(dx(g))
                             + missing_weight(z, order) / square(dz(g));
            }
        }
    }
    wave.set_velocity(velocity);
    initialise(wave, phi, f(dt));
    for (int n = 1; n < steps; ++n) {
        const double t = n * dt;
        for (std::size_t i = 0; i < phi.size(); ++i) {
            forcing[i] = static_cast<Real>(inertia[i] + damping[i] * (1 + 40 * t) + stiffness[i] * f(t));
        }
        wave.advance(forcing);
    }
    return error(g, wave.current(), phi, f(0.15));
}

template<class Real>
Error temporal(int order, int steps, Execution execution) {
    const auto g = rectangle(1);
    const double dt = 0.17 / steps;
    const double omega = std::sqrt(eigenvalue(g, 4, 2, order));
    const auto phi = sine(g, 4, 2);
    WaveStepper<Real> wave({g, dt, order, Boundary::dirichlet}, execution);
    wave.set_velocity(std::vector<Real>(phi.size(), 1));
    initialise(wave, phi, std::cos(omega * dt));
    for (int n = 1; n < steps; ++n) wave.advance();
    return error(g, wave.current(), phi, std::cos(omega * 0.17));
}

void refinement(const char* name, auto solve, double low, double high, double tolerance,
                double peak_tolerance) {
    Error last{};
    for (int scale : {1, 2, 4}) {
        const auto e = solve(scale);
        std::cout << name << " scale=" << scale << " L2=" << e.absolute
                  << " relative=" << e.relative << " max=" << e.maximum;
        if (scale > 1) {
            const double rate = std::log2(last.relative / e.relative);
            std::cout << " rate=" << rate;
            require(rate >= low && rate <= high, "Unexpected refinement rate");
        }
        std::cout << '\n';
        last = e;
    }
    require(last.relative < tolerance && last.maximum < peak_tolerance, "Finest field failed tolerance");
}

template<class Real>
double phase_speed(int order, std::size_t intervals, int mx, int mz, Execution execution) {
    const Grid2D g{{intervals + 1, intervals + 1}, 1, 1};
    const double dt = 0.36 / intervals;
    const double omega = std::sqrt(eigenvalue(g, mx, mz));
    const auto phi = sine(g, mx, mz);
    WaveStepper<Real> wave({g, dt, order, Boundary::dirichlet}, execution);
    wave.set_velocity(std::vector<Real>(phi.size(), 1));
    initialise(wave, phi, std::cos(omega * dt));
    // Project onto the spatial mode and fit its scalar three-level recurrence.
    const auto project = [&](auto u) { return std::inner_product(phi.begin(), phi.end(), u.begin(), 0.0); };
    double a = project(wave.previous()), b = project(wave.current());
    double numerator = 0, denominator = 0;
    const auto steps = 3 * intervals / 2;
    for (std::size_t n = 1; n < steps; ++n) {
        wave.advance();
        const double c = project(wave.current());
        numerator += b * (a + c);
        denominator += 2 * b * b;
        a = b;
        b = c;
    }
    const double measured = std::acos(numerator / denominator) / (omega * dt);
    const double predicted = 2 * std::asin(dt * std::sqrt(eigenvalue(g, mx, mz, order)) / 2) / (omega * dt);
    const auto e = error(g, wave.current(), phi, std::cos(omega * dt * steps));
    std::cout << "standing N=" << intervals << " mode=" << mx << ',' << mz
              << " speed=" << measured << " symbol_delta=" << measured - predicted
              << " phase_error=" << (measured - 1) * omega * dt * steps << " max=" << e.maximum << '\n';
    require(std::abs(measured - predicted) < (std::is_same_v<Real, float> ? 3e-5 : 5e-12),
            "Measured phase speed disagrees with the stencil symbol");
    if (intervals == 64) {
        require(e.maximum < (order == 2 ? 0.06 : 0.01), "Standing-wave field failed tolerance");
    }
    return measured;
}

// Dirichlet stiffness along each axis is (B + B^2/12)/h^2 at order four.
// For zero extension include the two exterior terms of (B a, B b).
template<class Real>
double energy(const WaveStepper<Real>& wave, const Scheme& scheme, std::span<const double> mass) {
    const auto a = wave.previous(), b = wave.current();
    const auto g = scheme.grid;
    const auto [nx, nz] = g.shape;
    const std::size_t wall = scheme.boundary == Boundary::dirichlet ? 1 : 0;
    double sum = 0;
    for (std::size_t i = wall; i + wall < nx; ++i) {
        for (std::size_t j = wall; j + wall < nz; ++j) {
            const auto p = i * nz + j;
            const auto axis = [&](std::size_t s, double h, bool left, bool right) {
                const auto diff = [&](auto u) {
                    return 2.0 * u[p] - (left ? 0 : u[p - s]) - (right ? 0 : u[p + s]);
                };
                double potential = a[p] * diff(b);
                if (scheme.space_order == 4) {
                    potential += diff(a) * diff(b) / 12;
                    if (left || right) potential += static_cast<double>(a[p]) * b[p] / 12;
                }
                return potential / square(h);
            };
            sum += mass[p] * square((static_cast<double>(b[p]) - a[p]) / scheme.dt)
                 + axis(nz, dx(g), i == 0, i + 1 == nx) + axis(1, dz(g), j == 0, j + 1 == nz);
        }
    }
    return sum * dx(g) * dz(g) / 2;
}

template<class Real>
void free_decay(int order, Execution execution) {
    const auto g = rectangle(1);
    const auto [nx, nz] = g.shape;
    const Scheme scheme{g, 0.02, order, Boundary::sponge, 3, 5};
    const auto phi = sine(g, 4, 2);
    std::vector<Real> velocity(phi.size()), old(phi.size());
    std::vector<double> mass(phi.size()), eta(phi.size());
    for (std::size_t i = 0; i < nx; ++i) {
        for (std::size_t j = 0; j < nz; ++j) {
            const auto p = i * nz + j;
            velocity[p] = static_cast<Real>(speed(g, i, j));
            eta[p] = loss_coefficient(std::min({i, j, nx - 1 - i, nz - 1 - j}));
            mass[p] = 1 / square(velocity[p]) + scheme.dt * eta[p] / 2;
        }
    }
    WaveStepper<Real> wave(scheme, execution);
    wave.set_velocity(velocity);
    initialise(wave, phi, 1);
    const double initial = energy(wave, scheme, mass);
    double dissipated = 0, defect = 0, now = initial;
    for (int n = 1; n <= 300; ++n) {
        std::copy(wave.previous().begin(), wave.previous().end(), old.begin());
        wave.advance();
        now = energy(wave, scheme, mass);
        require(now > 0 && std::isfinite(now), "Invalid damped energy");
        double loss = 0;
        for (std::size_t p = 0; p < old.size(); ++p) {
            const double difference = static_cast<double>(wave.current()[p]) - old[p];
            loss += eta[p] * square(difference / (2 * scheme.dt));
        }
        dissipated += scheme.dt * dx(g) * dz(g) * loss;
        defect = std::max(defect, std::abs((now + dissipated) / initial - 1));
    }
    std::cout << "decay E_final/E0=" << now / initial << " budget_defect=" << defect << '\n';
    require(now / initial < 0.9, "Insufficient damping to exercise the energy budget");
    require(defect < (std::is_same_v<Real, float> ? 2e-4 : 5e-12), "Energy loss disagrees with damping");
}

template<class Real>
void long_run(int order, Execution execution) {
    const auto g = rectangle(2);
    const double dt = 0.015;
    const auto phi = sine(g, 4, 2);
    const double theta = 2 * std::asin(dt * std::sqrt(eigenvalue(g, 4, 2, order)) / 2);
    const Scheme scheme{g, dt, order, Boundary::dirichlet};
    WaveStepper<Real> wave(scheme, execution);
    wave.set_velocity(std::vector<Real>(phi.size(), 1));
    initialise(wave, phi, std::cos(theta));
    const std::vector<double> mass(phi.size(), 1);
    const double initial = energy(wave, scheme, mass);
    double drift = 0, maximum = 0;
    for (int n = 2; n <= 4000; ++n) {
        wave.advance();
        if (n % 20 != 0) continue;
        const double now = energy(wave, scheme, mass);
        require(now > 0 && std::isfinite(now), "Invalid discrete energy");
        drift = std::max(drift, std::abs(now / initial - 1));
        maximum = std::max(maximum, error(g, wave.current(), phi, std::cos(theta * n)).maximum);
    }
    std::cout << "long_run E0=" << initial << " drift=" << drift << " max=" << maximum << '\n';
    constexpr bool single = std::is_same_v<Real, float>;
    require(drift < (single ? 5e-4 : 2e-11), "Excessive long-run energy drift");
    require(maximum < (single ? 0.002 : 2e-10), "Excessive long-run modal error");
}

template<class Real>
void verify(int order, Execution execution) {
    std::cout << "\nfloat" << sizeof(Real) * 8 << " order=" << order << '\n';
    const bool fourth = order == 4;
    refinement("space", [&](int scale) {
        return manufactured<Real>(rectangle(scale), order, 16, false, execution);
    }, fourth ? 3.65 : 1.8, fourth ? 4.25 : 2.2, fourth ? 1e-4 : 0.01, fourth ? 0.00025 : 0.025);
    refinement("time", [&](int scale) { return temporal<Real>(order, 8 * scale, execution); },
               1.8, 2.2, 0.001, 0.001);
    refinement("loss", [&](int scale) {
        return manufactured<Real>(rectangle(1), order, 12 * scale, true, execution);
    }, 0.75, 1.25, 0.01, 0.025);
    for (std::size_t n : {16, 32, 64}) {
        const double near_axis = phase_speed<Real>(order, n, 1, 7, execution);
        const double diagonal = phase_speed<Real>(order, n, 5, 5, execution);
        std::cout << "directional_split=" << diagonal - near_axis << '\n';
        require(diagonal > near_axis, "Unexpected ordering of phase speeds");
    }
    long_run<Real>(order, execution);
    free_decay<Real>(order, execution);
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Execution execution = Execution::reference;
        if (argc > 1) {
            const std::string_view mode = argv[1];
            if (argc == 2 && mode == "cuda-baseline") execution = Execution::cuda_baseline;
            else if (argc == 2 && mode == "cuda") execution = Execution::cuda;
            else throw std::invalid_argument("Expected cuda-baseline or cuda");
            if (!wavesleuth::cuda_available()) return 77;
            std::cout << "execution=" << mode << '\n';
        }
        std::cout << std::setprecision(10);
        for (int order : {2, 4}) {
            verify<double>(order, execution);
            verify<float>(order, execution);
        }
    } catch (const std::exception& e) {
        std::cerr << "\nMode test failed: " << e.what() << '\n';
        return 1;
    }
}
