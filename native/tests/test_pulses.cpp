#include <wavesleuth/acoustic.hpp>

#include <cmath>
#include <complex>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace wavesleuth;

// Analytic normal-incidence solution and tolerance budget in docs/phase1/pulses.md.
constexpr Shape2D shape{177, 81};
constexpr std::size_t nt = 676;
constexpr double hx = 1.0 / 128, hz = 1.0 / 8, dt = 1.0 / 512;
constexpr double frequency = 5, delay = 1.5 / frequency;
constexpr double source_x = 48 * hx, near_x = 56 * hx, far_x = 112 * hx;
constexpr double c1 = 1, c2 = 1.5;
constexpr std::size_t jump = 84;
constexpr double interface_x = (jump - 0.5) * hx;
constexpr std::size_t near_receiver = 0, far_receiver = 1;

enum class Variant { uniform, layered, extended_sponge };

ForwardResult<double> propagate(Execution execution, Boundary boundary, Variant variant = Variant::uniform) {
    // Extend the taper beyond the original walls, leaving every interior loss unchanged.
    const std::size_t pad = variant == Variant::extended_sponge ? 24 : 0;
    const Shape2D box{shape.nx + 2 * pad, shape.nz + 2 * pad};
    const Grid2D grid{box, (box.nx - 1) * hx, (box.nz - 1) * hz};
    Scheme scheme{grid, dt, 4, boundary};
    if (boundary == Boundary::sponge) {
        scheme.sponge_width = 24 + pad;
        scheme.sponge_strength = pad ? 320 : 80;
    }
    Acquisition line;
    line.mode = ShotMode::simultaneous;
    for (std::size_t j = 1; j + 1 < shape.nz; ++j) {
        line.sources.push_back({source_x + pad * hx, (j + pad) * hz});
    }
    const double mid = 0.5 * grid.extent_z;
    line.receivers = {{near_x + pad * hx, mid}, {far_x + pad * hx, mid}};
    ForwardSolver<double> solver({scheme, nt, frequency, std::move(line)}, execution);
    std::vector<double> velocity(box.size(), c1);
    if (variant == Variant::layered) {
        for (std::size_t index = jump * shape.nz; index < velocity.size(); ++index) {
            velocity[index] = c2;
        }
    }
    ForwardResult<double> result;
    solver.run(velocity, result);
    if (result.traces.size() != 2 * nt) {
        throw std::runtime_error("Expected a single gather with two receivers");
    }
    return result;
}

double field_time(std::size_t row) {
    return (row + 1) * dt;
}

void check_pulse(std::string_view label, const ForwardResult<double>& result, std::size_t receiver,
                 double travel, double coefficient, double relative_limit) {
    const auto sample = [&](std::size_t row) { return result.traces[2 * row + receiver]; };
    const double arrival = delay + travel;
    double reference_norm2 = 0, error_norm2 = 0, projection = 0;
    std::complex<double> measured{}, predicted{};
    std::size_t trough = 0, crest = 0;
    for (std::size_t n = 1; n + 1 < nt; ++n) {
        const double tau = field_time(n) - arrival;
        if (std::abs(tau) > 0.15) {
            continue;
        }
        // The outgoing planar field is the time integral of the source pulse.
        const double p = std::numbers::pi * frequency * tau;
        const double exact = 0.5 * hx * c1 * coefficient * tau * std::exp(-p * p);
        const double u = sample(n);
        reference_norm2 += exact * exact;
        error_norm2 += (u - exact) * (u - exact);
        projection += u * exact;
        const auto phasor = std::polar(1.0, -2 * p);
        measured += u * phasor;
        predicted += exact * phasor;
        if (coefficient * u < coefficient * sample(trough)) trough = n;
        if (coefficient * u > coefficient * sample(crest)) crest = n;
    }
    if (trough == 0 || trough >= crest) {
        throw std::runtime_error("Missing or reversed pulse lobes");
    }
    // Locate the rising crossing after correcting for the reflection polarity.
    std::size_t n = trough;
    while (n < crest && coefficient * sample(n + 1) < 0) ++n;
    const double crossing = field_time(n) - dt * sample(n) / (sample(n + 1) - sample(n));
    const double relative = std::sqrt(error_norm2 / reference_norm2);
    std::cout << label << "  predicted_s=" << arrival << "  measured_s=" << crossing
              << "  error_steps=" << (crossing - arrival) / dt << "  relative_L2=" << relative
              << "  phase_rad=" << std::arg(measured * std::conj(predicted))
              << "  coefficient=" << coefficient * projection / reference_norm2 << '\n';
    if (!(std::abs(crossing - arrival) < 0.5 * dt && relative < relative_limit)) {
        throw std::runtime_error("Pulse travel time or signed waveform outside tolerance");
    }
}

void check_sponge(Execution execution, const ForwardResult<double>& exterior) {
    const auto sponge = propagate(execution, Boundary::sponge);
    check_pulse("sponge direct", sponge, near_receiver, (near_x - source_x) / c1, 1, 0.025);
    const auto extended = propagate(execution, Boundary::sponge, Variant::extended_sponge);
    double bare_norm2 = 0, sponge_norm2 = 0, difference_norm2 = 0;
    for (std::size_t n = 1; n + 1 < nt; ++n) {
        if (field_time(n) >= 0.5625) {
            const auto index = 2 * n + near_receiver;
            const double u = exterior.traces[index];
            const double v = sponge.traces[index];
            const double difference = v - extended.traces[index];
            bare_norm2 += u * u;
            sponge_norm2 += v * v;
            difference_norm2 += difference * difference;
        }
    }
    const double ratio = std::sqrt(sponge_norm2 / bare_norm2);
    std::cout << "sponge late norm ratio=" << ratio
              << "  change with extended layer=" << std::sqrt(difference_norm2 / bare_norm2) << '\n';
    if (!(ratio < 0.25)) {
        throw std::runtime_error("Insufficient sponge attenuation of the reflected pulse");
    }
}

void test_pulses(Execution execution) {
    const auto fixed = propagate(execution, Boundary::dirichlet);
    check_pulse("uniform", fixed, far_receiver, (far_x - source_x) / c1, 1, 0.025);
    check_pulse("fixed wall", fixed, near_receiver, (source_x + near_x) / c1, -1, 0.025);

    const auto layered = propagate(execution, Boundary::dirichlet, Variant::layered);
    const double incident_time = (interface_x - source_x) / c1;
    const double reflection = (c2 - c1) / (c2 + c1);
    check_pulse("transmitted", layered, far_receiver, incident_time + (far_x - interface_x) / c2,
                1 + reflection, 0.045);
    check_pulse("reflected", layered, near_receiver, incident_time + (interface_x - near_x) / c1,
                reflection, 0.045);

    const auto exterior = propagate(execution, Boundary::zero_exterior);
    const double r = 7 - 4 * std::sqrt(3.0);
    const double wall_offset = hx * (1 - r / (1 - r));
    check_pulse("zero exterior", exterior, near_receiver,
                (source_x + near_x + 2 * wall_offset) / c1, -1, 0.025);
    check_sponge(execution, exterior);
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
            if (!cuda_available()) return 77;
            std::cout << "execution=" << mode << '\n';
        }
        std::cout << std::setprecision(9);
        test_pulses(execution);
    } catch (const std::exception& error) {
        std::cerr << "Pulse test failed: " << error.what() << '\n';
        return 1;
    }
}
