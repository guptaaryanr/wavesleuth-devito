#pragma once
#include <cmath>
#include <cstddef>

namespace wavesleuth::detail {

// The centre is always valid. Only a scalar boundary strip needs ghost values.
template<int Order, bool Interior, class T>
inline T difference(const T* p, std::size_t i, std::size_t count,
                    std::size_t stride, bool wall) noexcept {
    const T left = (Interior || i > 0) ? *(p - stride) : 0;
    const T right = (Interior || i + 1 < count) ? *(p + stride) : 0;
    const T near = (left - *p) + (right - *p);
    if constexpr (Order == 2) {
        return near;
    } else {
        const T ghost = wall ? -*p : 0;
        const T far_left = (Interior || i >= 2) ? *(p - 2 * stride) : ghost;
        const T far_right = (Interior || i + 2 < count) ? *(p + 2 * stride) : ghost;
        const T far = (far_left - *p) + (far_right - *p);
        return (16 * near - far) / 12;
    }
}

template<class T>
struct Update {
    std::size_t nx, nz;
    const T *mass, *damping;
    T ix2, iz2, k2, k;
    bool wall;

    template<int Order, bool Interior>
    int segment(std::size_t x, std::size_t begin, std::size_t end,
                const T* current, T* __restrict previous) const noexcept {
        int bad = 0;
#if defined(_OPENMP)
        #pragma omp simd reduction(|:bad)
#endif
        for (std::size_t z = begin; z < end; ++z) {
            const auto i = x * nz + z;
            const T* u = current + i;
            const T laplace = ix2 * difference<Order, Interior>(u, x, nx, nz, wall)
                            + iz2 * difference<Order, Interior>(u, z, nz, 1, wall);
            const T increment = mass[i] * (*u - previous[i]) + k2 * laplace;
            // Only the same-index old value is needed. Reuse its cache line.
            const T value = *u + increment / (mass[i] + k * damping[i]);
            previous[i] = value;
            bad |= !std::isfinite(value);
        }
        return bad;
    }

    template<int Order>
    int row(std::size_t x, const T* current, T* previous) const noexcept {
        constexpr std::size_t radius = Order / 2;
        const std::size_t edge = wall ? 1 : 0;
        if (x < radius || x >= nx - radius)
            return segment<Order, false>(x, edge, nz - edge, current, previous);
        int bad = segment<Order, false>(x, edge, radius, current, previous);
        bad |= segment<Order, true>(x, radius, nz - radius, current, previous);
        bad |= segment<Order, false>(x, nz - radius, nz - edge, current, previous);
        return bad;
    }
};

}  // namespace wavesleuth::detail
