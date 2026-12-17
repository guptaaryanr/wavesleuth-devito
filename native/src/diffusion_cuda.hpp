#pragma once

#include <wavesleuth/krylov.hpp>
#include <wavesleuth/material.hpp>

namespace wavesleuth::detail {

// The caller validates the finite-volume coefficients and solve options.
// wx[i], wz[i] include the reciprocal squared spacings on forward faces.
template<class T>
CGResult<T> cuda_diffuse(Shape2D shape, std::span<const T> wx, std::span<const T> wz,
                         T tau, std::span<const T> rhs, CGOptions options, bool fused);

}  // namespace wavesleuth::detail
