#include "wavesleuth/material.hpp"

#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace wavesleuth {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "WaveSleuth requires IEEE 754 binary32 floats");

std::size_t Shape2D::size() const {
    if (nx == 0 || nz == 0) {
        throw std::invalid_argument("Both grid dimensions must be positive");
    }
    if (nx > std::numeric_limits<std::size_t>::max() / nz) {
        throw std::overflow_error("Grid element count overflows size_t");
    }
    return nx * nz;
}

template<class Real>
static void convert_field(Shape2D shape, std::span<const Real> velocity, std::span<Real> output) {
    const auto count = shape.size();
    if (velocity.size() != count || output.size() != count) {
        throw std::invalid_argument("Velocity and output sizes must both equal nx * nz");
    }
    // std::less gives a total order even for pointers to different allocations.
    const std::less<const Real*> before;
    if (before(velocity.data(), output.data() + count) &&
        before(output.data(), velocity.data() + count)) {
        throw std::invalid_argument("Velocity and output buffers must not overlap");
    }

    // Validate the entire field before writing, without allocating a scratch field.
    for (const Real v : velocity) {
        if (!std::isfinite(v) || v <= Real{0}) {
            throw std::invalid_argument("Velocity must be finite and positive");
        }
        const Real square = v * v;
        if (!std::isfinite(square) || square == Real{0}) {
            throw std::invalid_argument("Squared velocity is outside the positive field range");
        }
        const Real m = Real{1} / square;
        if (!std::isfinite(m) || m <= Real{0}) {
            throw std::invalid_argument("Squared slowness is outside the positive field range");
        }
    }
    for (std::size_t i = 0; i < count; ++i) {
        output[i] = Real{1} / (velocity[i] * velocity[i]);
    }
}

void squared_slowness(Shape2D shape, std::span<const float> velocity, std::span<float> output) {
    convert_field(shape, velocity, output);
}

void squared_slowness(Shape2D shape, std::span<const double> velocity, std::span<double> output) {
    convert_field(shape, velocity, output);
}

}  // namespace wavesleuth
