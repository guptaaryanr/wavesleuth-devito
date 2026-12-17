#pragma once

#include <cstddef>
#include <span>

namespace wavesleuth {

struct Shape2D {
    std::size_t nx{};
    std::size_t nz{};

    // Reject empty axes and products that overflow std::size_t.
    [[nodiscard]] std::size_t size() const;
};

// Convert velocity (length/time) to squared slowness (time/length)^2 in the field precision.
// Each span borrows shape.size() contiguous values indexed by ix * shape.nz + iz.
// The spans must be disjoint and are never retained. Velocity, its square and
// the reciprocal of the square must all be positive and finite in the field precision.
// Invalid arguments leave output untouched and throw
// std::invalid_argument, or std::overflow_error for a shape product overflow.
void squared_slowness(Shape2D shape, std::span<const float> velocity, std::span<float> output);
void squared_slowness(Shape2D shape, std::span<const double> velocity, std::span<double> output);

}  // namespace wavesleuth
