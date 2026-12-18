#pragma once
#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace wavesleuth::detail::survey {

inline void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

inline std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("Output element count overflows size_t");
    }
    return a * b;
}

template<class T>
bool positive(T value) {
    return std::isfinite(value) && value > 0;
}

template<class Real>
struct Scales {
    Real inv_dx2, inv_dz2, dt2;
};

template<class Real>
Scales<Real> grid_scales(Scheme scheme) {
    const auto& grid = scheme.grid;
    const auto [nx, nz] = grid.shape;
    (void)grid.shape.size();
    require(nx >= 5 && nz >= 5, "Grid dimensions must be at least five");
    require(positive(grid.extent_x) && positive(grid.extent_z), "Invalid grid extent");
    require(positive(scheme.dt), "Time step must be finite and positive");
    require(scheme.space_order == 2 || scheme.space_order == 4, "Spatial order must be 2 or 4");
    require(scheme.boundary == Boundary::zero_exterior || scheme.boundary == Boundary::dirichlet ||
            scheme.boundary == Boundary::sponge, "Invalid boundary condition");
    require(std::isfinite(scheme.sponge_strength) && scheme.sponge_strength >= 0,
            "Sponge strength must be finite and non-negative");

    const double ix = static_cast<double>(nx - 1) / grid.extent_x;
    const double iz = static_cast<double>(nz - 1) / grid.extent_z;
    const auto inv_dx2 = static_cast<Real>(ix * ix);
    const auto inv_dz2 = static_cast<Real>(iz * iz);
    const auto dt2 = static_cast<Real>(scheme.dt * scheme.dt);
    // A subnormal squared step or inverse spacing can round by an order-one
    // fraction, invalidating a CFL calculation on the requested grid.
    require(std::isnormal(inv_dx2) && std::isnormal(inv_dz2) && std::isnormal(dt2),
            "Grid scaling or time step outside the selected precision");
    return {inv_dx2, inv_dz2, dt2};
}

// Taper distances use global grid coordinates even for a local slab.
template<class Real>
std::vector<Real> damping_rows(Scheme scheme, std::size_t first, std::size_t count) {
    const auto [nx, nz] = scheme.grid.shape;
    std::vector<Real> damping(count * nz);
    const auto width = std::min(scheme.sponge_width, std::min(nx, nz) / 2 - 1);
    if (scheme.boundary == Boundary::sponge && width && scheme.sponge_strength > 0) {
        const Real strength = static_cast<Real>(scheme.sponge_strength);
        require(positive(strength) && positive(strength * static_cast<Real>(scheme.dt)),
                "Sponge outside the selected precision");
        for (std::size_t x = first; x < first + count; ++x) {
            for (std::size_t z = 0; z < nz; ++z) {
                const auto dist = std::min({x, nx - 1 - x, z, nz - 1 - z});
                if (dist < width) {
                    const Real taper = static_cast<Real>(width - dist) / static_cast<Real>(width);
                    damping[(x - first) * nz + z] = strength * taper * taper;
                }
            }
        }
    }
    return damping;
}

// Velocity and coefficients cover a nonempty set of whole rows.
template<class Real>
void stage_mass(Scheme scheme, Scales<Real> scales, std::span<const Real> velocity,
                std::span<const Real> damping, std::span<Real> mass) {
    const auto& grid = scheme.grid;
    require(velocity.size() == mass.size() && !velocity.empty(), "Velocity shape mismatch");
    const double vmax = *std::max_element(velocity.begin(), velocity.end());
    const double ix = static_cast<double>(grid.shape.nx - 1) / grid.extent_x;
    const double iz = static_cast<double>(grid.shape.nz - 1) / grid.extent_z;
    const double cfl = vmax * scheme.dt * std::hypot(ix, iz);
    const double limit = scheme.space_order == 2 ? 1.0 : std::sqrt(0.75);
    require(cfl < limit, "Velocity and time step violate the spatial order's CFL limit");

    squared_slowness({mass.size() / grid.shape.nz, grid.shape.nz}, velocity, mass);
    Real minimum_mass = mass.front();
    bool valid_mass = true;
    for (std::size_t i = 0; i < mass.size(); ++i) {
        minimum_mass = std::min(minimum_mass, mass[i]);
        valid_mass &= positive(mass[i] + static_cast<Real>(scheme.dt) * damping[i]);
    }
    // Recheck using the actual stored coefficients as well as physical inputs.
    const double stored_cfl = std::sqrt(static_cast<double>(scales.dt2)) /
        std::sqrt(static_cast<double>(minimum_mass)) *
        std::hypot(std::sqrt(static_cast<double>(scales.inv_dx2)), std::sqrt(static_cast<double>(scales.inv_dz2)));
    if (!valid_mass || !std::isnormal(minimum_mass) || !(stored_cfl < limit)) {
        std::fill(mass.begin(), mass.end(), Real{0});
        throw std::invalid_argument("Mass or CFL outside the selected precision");
    }
}

template<class Real>
std::vector<Real> pulse(const ForwardConfig& config, std::size_t gathers) {
    const auto& acquisition = config.acquisition;
    require(!acquisition.sources.empty() && !acquisition.receivers.empty(),
            "At least one source and one receiver are required");
    require(acquisition.mode == ShotMode::simultaneous || acquisition.mode == ShotMode::sequential,
            "Invalid shot mode");
    require(config.nt >= 3, "At least three time levels are required");
    require(positive(config.frequency), "Frequency must be finite and positive");
    const double end = static_cast<double>(config.nt - 1) * config.scheme.dt;
    require(positive(static_cast<Real>(end)) && std::isfinite(end * config.frequency),
            "Time range outside the selected precision");
    product(product(gathers, config.nt), acquisition.receivers.size());

    std::vector<Real> wavelet(config.nt);
    for (std::size_t n = 0; n < config.nt; ++n) {
        const Real t = static_cast<Real>(n) * static_cast<Real>(config.scheme.dt);
        const double p = std::numbers::pi * (config.frequency * static_cast<double>(t) - 1.5);
        // exp(-p^2) and the complete pulse both round to zero beyond this tail.
        wavelet[n] = std::abs(p) > 28 ? Real{0}
            : static_cast<Real>((1 - 2 * p * p) * std::exp(-p * p));
    }
    return wavelet;
}

template<class Real>
Stencil<Real> stencil(const Grid2D& grid, Point p) {
    const auto [nx, nz] = grid.shape;
    auto cell = [](double x, double length, std::size_t nodes) {
        require(x >= 0 && x <= length, "Acquisition coordinate outside grid");
        const double r = (x / length) * static_cast<double>(nodes - 1);
        const auto i = std::min(static_cast<std::size_t>(r), nodes - 2);
        return std::pair{i, static_cast<Real>(r - static_cast<double>(i))};
    };
    const auto [x, a] = cell(p.x, grid.extent_x, nx);
    const auto [z, b] = cell(p.z, grid.extent_z, nz);
    const auto i = x * nz + z;
    return {{i, i + 1, i + nz, i + nz + 1},
            {(1 - a) * (1 - b), (1 - a) * b, a * (1 - b), a * b}};
}

}  // namespace wavesleuth::detail::survey
