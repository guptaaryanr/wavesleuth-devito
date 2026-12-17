#pragma once
#include <wavesleuth/adjoint.hpp>

namespace wavesleuth::detail {

// Benchmarks can request event timing and controlled launch variants.
// Production propagation creates no events.
struct CudaProfile {
    std::size_t bytes{};
    double allocation_ms{}, wait_ms{};
    float upload_ms{}, reset_ms{}, steps_ms{}, download_ms{};
    int registers{}, blocks_per_sm{}, shared_bytes{}, local_bytes{};
};

struct Launch {
    unsigned z{16}, x{16};
    bool transpose{}, tile{}, fuse{};
};

// The CPU library and callers never need CUDA headers. Each instance owns
// its stream, persistent fields and any acquisition data.
template<class T>
class Device {
public:
    virtual ~Device() = default;
    static std::unique_ptr<Device> create(Scheme scheme, Execution mode,
                                         std::span<const T> damping, T dx2, T dz2, T dt2);

    virtual void reset() = 0;
    virtual void advance(std::span<const T> mass, std::span<const T> previous,
                         std::span<const T> current, std::span<const T> forcing,
                         std::span<T> next) = 0;

    virtual void configure(std::span<const Stencil<T>> sources,
                           std::span<const Stencil<T>> receivers, std::span<const T> wavelet,
                           std::size_t gathers, std::size_t snapshot_values) = 0;
    virtual void prepare(std::span<const T> velocity) = 0;
    virtual void run(std::span<const T> mass, ForwardResult<T>& result) = 0;
    virtual void differentiate(const FieldRequest<T>&, FieldResult<T>&) = 0;
    virtual void measure(Launch launch, CudaProfile& profile) = 0;
};

struct CudaExperiment {
    template<class T>
    static void measure(ForwardSolver<T>& solver, Launch launch, CudaProfile& profile) {
        solver.stepper_.device_->measure(launch, profile);
    }
};

}  // namespace wavesleuth::detail
