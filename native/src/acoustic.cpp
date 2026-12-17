#include <wavesleuth/acoustic.hpp>
#include "device.hpp"
#include "population.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <utility>

namespace wavesleuth {
namespace {

void require(bool valid, const char* message) {
    if (!valid) {
        throw std::invalid_argument(message);
    }
}

std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::overflow_error("Output element count overflows size_t");
    }
    return a * b;
}

template<class T>
bool positive(T value) {
    return std::isfinite(value) && value > 0;
}

template<int Order, class T>
T second(const T* u, std::size_t i, std::size_t n, std::size_t stride, bool wall) {
    // For zero extension the edge node itself evolves. For a pressure-release
    // wall only interior nodes reach here, so a second neighbour beyond the
    // wall is the odd reflection of this node.
    const T left = i ? *(u - stride) : T{0};
    const T right = i + 1 < n ? *(u + stride) : T{0};
    const T near = (left - *u) + (right - *u);
    if constexpr (Order == 2) {
        return near;
    } else {
        const T ghost = wall ? -*u : T{0};
        const T far_left = i >= 2 ? *(u - 2 * stride) : ghost;
        const T far_right = i + 2 < n ? *(u + 2 * stride) : ghost;
        const T far = (far_left - *u) + (far_right - *u);
        return (16 * near - far) / 12;
    }
}

}  // namespace

#ifndef WAVESLEUTH_CUDA
bool cuda_compiled() noexcept { return false; }
CudaStatus cuda_status() {
    return {false, false, "Rebuild with WAVESLEUTH_ENABLE_CUDA=ON"};
}
#else
bool cuda_compiled() noexcept { return true; }
#endif

template<class Real>
std::vector<Real> detail::make_damping(Scheme scheme) {
    const auto [nx, nz] = scheme.grid.shape;
    std::vector<Real> damping(scheme.grid.shape.size());
    const auto width = std::min(scheme.sponge_width, std::min(nx, nz) / 2 - 1);
    if (scheme.boundary == Boundary::sponge && width && scheme.sponge_strength > 0) {
        const Real strength = static_cast<Real>(scheme.sponge_strength);
        require(positive(strength) && positive(strength * static_cast<Real>(scheme.dt)),
                "Sponge outside the selected precision");
        for (std::size_t x = 0; x < nx; ++x) {
            for (std::size_t z = 0; z < nz; ++z) {
                const auto dist = std::min({x, nx - 1 - x, z, nz - 1 - z});
                if (dist < width) {
                    const Real taper = static_cast<Real>(width - dist) / static_cast<Real>(width);
                    damping[x * nz + z] = strength * taper * taper;
                }
            }
        }
    }
    return damping;
}

template std::vector<float> detail::make_damping<float>(Scheme);
template std::vector<double> detail::make_damping<double>(Scheme);

template<class Real> WaveStepper<Real>::~WaveStepper() = default;
template<class Real> WaveStepper<Real>::WaveStepper(WaveStepper&&) noexcept = default;
template<class Real>
WaveStepper<Real>& WaveStepper<Real>::operator=(WaveStepper&&) noexcept = default;

template<class Real>
WaveStepper<Real>::WaveStepper(Scheme scheme, Execution execution)
    : WaveStepper(scheme, execution, false) {}

template<class Real>
WaveStepper<Real>::WaveStepper(Scheme scheme, Execution execution, bool shots) : scheme_(scheme) {
    const bool gpu = execution == Execution::cuda || execution == Execution::cuda_baseline;
    require(gpu || execution == Execution::reference, "Unknown stepper execution mode");
#ifndef WAVESLEUTH_CUDA
    require(!gpu, "Rebuild with WAVESLEUTH_ENABLE_CUDA=ON");
#endif
    const auto& grid = scheme.grid;
    const auto [nx, nz] = grid.shape;
    const auto count = grid.shape.size();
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
    inv_dx2_ = static_cast<Real>(ix * ix);
    inv_dz2_ = static_cast<Real>(iz * iz);
    dt2_ = static_cast<Real>(scheme.dt * scheme.dt);
    // A subnormal squared step or inverse spacing can round by an order-one
    // fraction, invalidating a CFL calculation on the requested grid.
    require(std::isnormal(inv_dx2_) && std::isnormal(inv_dz2_) && std::isnormal(dt2_),
            "Grid scaling or time step outside the selected precision");

    if (!gpu || !shots) {
        mass_.resize(count);
        previous_.resize(count);
        current_.resize(count);
    }
    damping_ = detail::make_damping<Real>(scheme);
    if (execution != Execution::cuda || !shots) next_.resize(count);
#ifdef WAVESLEUTH_CUDA
    if (gpu) device_ = detail::Device<Real>::create(scheme, execution, damping_, inv_dx2_, inv_dz2_, dt2_);
    if (execution == Execution::cuda && shots) std::vector<Real>().swap(damping_);
#endif
}

template<class Real>
void WaveStepper<Real>::stage_mass(std::span<const Real> velocity) {
    const auto& grid = scheme_.grid;
    require(velocity.size() == next_.size() && !velocity.empty(), "Velocity shape mismatch");
    const double vmax = *std::max_element(velocity.begin(), velocity.end());
    const double ix = static_cast<double>(grid.shape.nx - 1) / grid.extent_x;
    const double iz = static_cast<double>(grid.shape.nz - 1) / grid.extent_z;
    const double cfl = vmax * scheme_.dt * std::hypot(ix, iz);
    const double limit = scheme_.space_order == 2 ? 1.0 : std::sqrt(0.75);
    require(cfl < limit, "Velocity and time step violate the spatial order's CFL limit");

    // Stage the new mass in the spare plane. Invalid input leaves the last
    // valid model and both live time levels intact.
    squared_slowness(grid.shape, velocity, std::span<Real>(next_));
    Real minimum_mass = next_.front();
    bool valid_mass = true;
    for (std::size_t i = 0; i < next_.size(); ++i) {
        minimum_mass = std::min(minimum_mass, next_[i]);
        valid_mass &= positive(next_[i] + static_cast<Real>(scheme_.dt) * damping_[i]);
    }
    // Recheck using the actual stored coefficients as well as physical inputs.
    const double stored_cfl = std::sqrt(static_cast<double>(dt2_)) /
        std::sqrt(static_cast<double>(minimum_mass)) *
        std::hypot(std::sqrt(static_cast<double>(inv_dx2_)), std::sqrt(static_cast<double>(inv_dz2_)));
    if (!valid_mass || !std::isnormal(minimum_mass) || !(stored_cfl < limit)) {
        std::fill(next_.begin(), next_.end(), Real{0});
        throw std::invalid_argument("Mass or CFL outside the selected precision");
    }
}

template<class Real>
void WaveStepper<Real>::set_velocity(std::span<const Real> velocity) {
    stage_mass(velocity);
    mass_.swap(next_);
    ready_ = true;
    reset();
}

template<class Real>
void WaveStepper<Real>::reset(std::span<const Real> u0, std::span<const Real> u1) {
    const auto [nx, nz] = scheme_.grid.shape;
    for (const auto field : {u0, u1}) {
        if (field.empty()) continue;
        require(field.size() == mass_.size(), "Initial field shape mismatch");
        for (std::size_t i = 0; i < field.size(); ++i) {
            require(std::isfinite(field[i]), "Initial field must be finite");
            if (scheme_.boundary == Boundary::dirichlet &&
                (i < nz || i >= (nx - 1) * nz || i % nz == 0 || i % nz == nz - 1)) {
                require(field[i] == 0, "Initial field must vanish on a Dirichlet wall");
            }
        }
    }
    // Staging u0 also permits reset(current(), previous()).
    if (u0.empty()) std::fill(next_.begin(), next_.end(), Real{0});
    else std::copy(u0.begin(), u0.end(), next_.begin());
    if (u1.empty()) std::fill(current_.begin(), current_.end(), Real{0});
    else if (u1.data() != current_.data()) std::copy(u1.begin(), u1.end(), current_.begin());
    previous_.swap(next_);
    // Dirichlet endpoints are never written by the interior loop.
    if (scheme_.boundary == Boundary::dirichlet) std::fill(next_.begin(), next_.end(), Real{0});
    if (device_) device_->reset();
}

template<class Real>
void WaveStepper<Real>::advance(std::span<const Real> forcing) {
    if (!ready_ || current_.empty()) throw std::logic_error("Set velocity before advancing");
    require(forcing.empty() || forcing.size() == mass_.size(), "Forcing shape mismatch");
    for (const Real value : forcing) require(std::isfinite(value), "Forcing must be finite");
    if (device_) device_->advance(mass_, previous_, current_, forcing, next_);
    else if (scheme_.space_order == 2) step<2>(forcing);
    else step<4>(forcing);
    previous_.swap(current_);
    current_.swap(next_);
}

template<class Real>
template<int Order>
void WaveStepper<Real>::step(std::span<const Real> forcing) {
    const auto [nx, nz] = scheme_.grid.shape;
    const Real dt = static_cast<Real>(scheme_.dt);
    const bool wall = scheme_.boundary == Boundary::dirichlet;
    const std::size_t edge = wall ? 1 : 0;
    for (std::size_t x = edge; x < nx - edge; ++x) {
        for (std::size_t z = edge; z < nz - edge; ++z) {
            const auto i = x * nz + z;
            const Real* u = current_.data() + i;
            const Real laplace = inv_dx2_ * second<Order>(u, x, nx, nz, wall)
                               + inv_dz2_ * second<Order>(u, z, nz, 1, wall);
            const Real rhs = forcing.empty() ? laplace : laplace + forcing[i];
            const Real increment = mass_[i] * (*u - previous_[i]) + dt2_ * rhs;
            next_[i] = *u + increment / (mass_[i] + dt * damping_[i]);
            if (!std::isfinite(next_[i])) throw std::overflow_error("Nonfinite wavefield");
        }
    }
}

template<class Real>
ForwardSolver<Real>::ForwardSolver(ForwardConfig config, Execution execution)
    : execution_(execution), config_(std::move(config)), stepper_(config_.scheme,
        execution == Execution::optimized || execution == Execution::openmp
            ? Execution::reference : execution, true) {
#ifndef _OPENMP
    require(execution != Execution::openmp, "Rebuild with WAVESLEUTH_ENABLE_OPENMP=ON");
#endif
    const auto& acquisition = config_.acquisition;
    require(!acquisition.sources.empty() && !acquisition.receivers.empty(),
            "At least one source and one receiver are required");
    require(acquisition.mode == ShotMode::simultaneous || acquisition.mode == ShotMode::sequential,
            "Invalid shot mode");
    require(config_.nt >= 3, "At least three time levels are required");
    require(positive(config_.frequency), "Frequency must be finite and positive");
    const double end = static_cast<double>(config_.nt - 1) * config_.scheme.dt;
    require(positive(static_cast<Real>(end)) && std::isfinite(end * config_.frequency),
            "Time range outside the selected precision");
    product(product(gathers(), config_.nt), acquisition.receivers.size());

    sources_.reserve(acquisition.sources.size());
    receivers_.reserve(acquisition.receivers.size());
    for (const auto p : acquisition.sources) sources_.push_back(stencil(p));
    for (const auto p : acquisition.receivers) receivers_.push_back(stencil(p));

    wavelet_.resize(config_.nt);
    for (std::size_t n = 0; n < config_.nt; ++n) {
        const Real t = static_cast<Real>(n) * static_cast<Real>(config_.scheme.dt);
        const double p = std::numbers::pi * (config_.frequency * static_cast<double>(t) - 1.5);
        // exp(-p^2) and the complete pulse both round to zero beyond this tail.
        wavelet_[n] = std::abs(p) > 28 ? Real{0}
            : static_cast<Real>((1 - 2 * p * p) * std::exp(-p * p));
    }
    if (stepper_.device_) {
        const auto stride = std::max<std::size_t>(1, config_.nt / 12);
        const auto frames = config_.save_wavefield ? 1 + (config_.nt - 1) / stride : 0;
        stepper_.device_->configure(sources_, receivers_, wavelet_, gathers(),
                                   product(frames, config_.scheme.grid.shape.size()));
    }
}

template<class Real>
typename ForwardSolver<Real>::Stencil ForwardSolver<Real>::stencil(Point p) const {
    const auto& grid = config_.scheme.grid;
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

template<class Real>
std::size_t ForwardSolver<Real>::gathers() const {
    return config_.acquisition.mode == ShotMode::sequential ? config_.acquisition.sources.size() : 1;
}

template<class Real>
void ForwardSolver<Real>::run(std::span<const Real> velocity, ForwardResult<Real>& result,
                              bool sample_receivers) {
    if (sources_.empty() || receivers_.empty() || wavelet_.empty() ||
        ((execution_ == Execution::cuda || execution_ == Execution::cuda_baseline) && !stepper_.device_))
        throw std::logic_error("Cannot run a moved-from forward solver");
    const auto nt = config_.nt;
    const auto nr = sample_receivers ? receivers_.size() : 0;
    const auto size = config_.scheme.grid.shape.size();
    const auto stride = std::max<std::size_t>(1, nt / 12);
    const auto frames = config_.save_wavefield ? 1 + (nt - 1) / stride : 0;
    const auto frame_values = product(frames, size);
    // Complete validation before resizing a result that may own the input.
    if (execution_ == Execution::cuda) {
        require(velocity.size() == size, "Velocity shape mismatch");
        stepper_.device_->prepare(velocity);
    } else if (stepper_.device_) stepper_.stage_mass(velocity);
    else stepper_.set_velocity(velocity);

    result.traces.assign(product(product(gathers(), nt), nr), Real{0});
    result.final_wavefield.resize(config_.save_wavefield ? size : 0);
    result.snapshots.assign(frame_values, Real{0});
    if (stepper_.device_) {
        stepper_.device_->run(stepper_.next_, result);
        return;
    }
    for (std::size_t shot = 0; shot < gathers(); ++shot) {
        if (shot) stepper_.reset();
        if (execution_ != Execution::reference) {
            cpu_shot(shot, result);
            continue;
        }
        for (std::size_t n = 1; n < nt - 1; ++n) {
            stepper_.advance();
            if (!record(shot, n, stepper_.current_, result))
                throw std::overflow_error("Nonfinite source or receiver");
        }
    }
}

// Shared shot bookkeeping. Report failure to the caller so an OpenMP worker
// never has to unwind through a parallel region.
template<class Real>
bool ForwardSolver<Real>::record(std::size_t shot, std::size_t n, std::span<Real> u,
                                 ForwardResult<Real>& result) const noexcept {
    const auto nt = config_.nt;
    const auto size = u.size();
    const auto nr = result.traces.empty() ? 0 : receivers_.size();
    const auto end_source = gathers() == 1 ? sources_.size() : shot + 1;
    const auto stride = std::max<std::size_t>(1, nt / 12);
    const bool save = config_.save_wavefield && shot + 1 == gathers();
    // v1 grid load: inject into the new plane after the damped step.
    const Real signal = stepper_.dt2_ * wavelet_[n];
    for (std::size_t s = shot; s < end_source; ++s) {
        const auto& source = sources_[s];
        for (std::size_t j = 0; j < 4; ++j) {
            const auto i = source.indices[j];
            if (config_.scheme.boundary == Boundary::dirichlet) {
                const auto nz = config_.scheme.grid.shape.nz;
                if (i < nz || i >= size - nz || i % nz == 0 || i % nz == nz - 1) continue;
            }
            u[i] += signal * source.weights[j] / stepper_.mass_[i];
            if (!std::isfinite(u[i])) return false;
        }
    }

    // Receiver row n samples u^(n+1). Endpoint rows remain zero.
    for (std::size_t r = 0; r < nr; ++r) {
        const auto& receiver = receivers_[r];
        Real value = 0;
        for (std::size_t j = 0; j < 4; ++j) {
            value += receiver.weights[j] * u[receiver.indices[j]];
        }
        if (!std::isfinite(value)) return false;
        result.traces[(shot * nt + n) * nr + r] = value;
    }
    if (save && (n + 1) % stride == 0) {
        std::copy(u.begin(), u.end(), result.snapshots.data() + (n + 1) / stride * size);
    }
    if (save && n + 2 == nt) {
        std::copy(u.begin(), u.end(), result.final_wavefield.begin());
    }
    return true;
}

template class WaveStepper<float>;
template class WaveStepper<double>;
template class ForwardSolver<float>;
template class ForwardSolver<double>;

}  // namespace wavesleuth
