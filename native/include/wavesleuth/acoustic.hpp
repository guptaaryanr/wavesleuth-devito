#pragma once

#include <wavesleuth/material.hpp>

#include <array>
#include <cstddef>
#include <span>
#include <vector>

namespace wavesleuth {

enum class Boundary { zero_exterior, sponge, dirichlet };
enum class ShotMode { simultaneous, sequential };
enum class Execution { reference, optimized, openmp };

struct Grid2D {
    Shape2D shape;
    double extent_x;
    double extent_z;
};

struct Scheme {
    Grid2D grid;
    double dt;
    int space_order;
    Boundary boundary{Boundary::zero_exterior};
    std::size_t sponge_width{};
    double sponge_strength{};
};

struct Point {
    double x;
    double z;
};

struct Acquisition {
    std::vector<Point> sources;
    std::vector<Point> receivers;
    ShotMode mode{ShotMode::simultaneous};
};

struct ForwardConfig {
    Scheme scheme;
    std::size_t nt;
    double frequency;
    Acquisition acquisition;
    bool save_wavefield{false};
};

template<class Real>
struct ForwardResult {
    std::vector<Real> traces;           // gather, time, receiver
    std::vector<Real> final_wavefield;  // last gather, x, z
    std::vector<Real> snapshots;        // last gather, frame, x, z
};

template<class Real>
class ForwardSolver;

// Dense right-hand side for initial-value and manufactured-solution problems.
// All planes are contiguous in (x,z) order. Views expire at the next mutation.
template<class Real>
class WaveStepper {
public:
    explicit WaveStepper(Scheme scheme);
    WaveStepper(const WaveStepper&) = delete;
    WaveStepper& operator=(const WaveStepper&) = delete;
    WaveStepper(WaveStepper&&) noexcept = default;
    WaveStepper& operator=(WaveStepper&&) noexcept = default;

    // Borrow the velocity during this call. Set material and start from rest.
    void set_velocity(std::span<const Real> velocity);
    void reset(std::span<const Real> u0 = {}, std::span<const Real> u1 = {});
    void advance(std::span<const Real> forcing = {});
    [[nodiscard]] std::span<const Real> previous() const { return previous_; }
    [[nodiscard]] std::span<const Real> current() const { return current_; }

private:
    friend class ForwardSolver<Real>;
    template<int Order> void step(std::span<const Real> forcing);
    Scheme scheme_;
    Real inv_dx2_, inv_dz2_, dt2_;
    std::vector<Real> mass_, damping_, previous_, current_, next_;
    bool ready_{false};
};

// A single caller owns the mutable workspace. All shots use one material update.
template<class Real>
class ForwardSolver {
public:
    explicit ForwardSolver(ForwardConfig config, Execution execution = Execution::reference);
    [[nodiscard]] const ForwardConfig& config() const { return config_; }
    [[nodiscard]] std::size_t gathers() const;

    // Result storage belongs to the caller and can be reused across runs.
    // Omitting sampling leaves traces empty, useful for measuring its cost.
    void run(std::span<const Real> velocity, ForwardResult<Real>& result,
             bool sample_receivers = true);

private:
    struct Stencil {
        std::array<std::size_t, 4> indices;
        std::array<Real, 4> weights;
    };
    [[nodiscard]] Stencil stencil(Point p) const;
    bool record(std::size_t shot, std::size_t n, std::span<Real> field,
                ForwardResult<Real>& result) const noexcept;
    template<int Order> void propagate_shot(std::size_t shot, ForwardResult<Real>& result);
    void cpu_shot(std::size_t shot, ForwardResult<Real>& result);
    Execution execution_;
    ForwardConfig config_;
    WaveStepper<Real> stepper_;
    std::vector<Stencil> sources_, receivers_;
    std::vector<Real> wavelet_;
};

extern template class WaveStepper<float>;
extern template class WaveStepper<double>;
extern template class ForwardSolver<float>;
extern template class ForwardSolver<double>;

}  // namespace wavesleuth
