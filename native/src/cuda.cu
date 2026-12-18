#include "device.hpp"
#include "objective.hpp"

#include "cuda_resources.cuh"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wavesleuth {
namespace {

using cuda_detail::Buffer;
using cuda_detail::check;
using cuda_detail::Pending;
using cuda_detail::Stream;

using std::size_t;
using detail::Stencil;
struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "create timing event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
};

// Bind each workspace to its construction device, even when another Python
// thread calls it. Leave the caller's device selection unchanged.
struct SelectDevice {
    int previous{};
    bool changed{};
    explicit SelectDevice(int id) {
        check(cudaGetDevice(&previous), "get current device");
        changed = id != previous;
        if (changed) check(cudaSetDevice(id), "select workspace device");
    }
    ~SelectDevice() { if (changed) cudaSetDevice(previous); }
};

template<class T>
struct Parameters {
    size_t nx, nz;
    T ix2, iz2, k2, k;
    bool wall;
    const T *mass, *damping;
    int* error;

    __device__ bool fixed(size_t x, size_t z) const {
        return wall && (!x || x + 1 == nx || !z || z + 1 == nz);
    }
    __device__ void validate(T value) const {
        if (!isfinite(value)) atomicExch(error, 1);
    }
};

struct Stability {
    double dt, inverse_spacing, stored_dt, stored_inverse_spacing, limit;
};

// For positive velocity the largest physical CFL occurs at max(v), and
// the largest stored CFL at min(m). Test each node against both limits.
template<class T>
__global__ void material(T* values, Parameters<T> p, Stability cfl) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= p.nx * p.nz) return;
    const T v = values[i];
    const T square = v * v;
    const T m = T{1} / square;
    values[i] = m;
    constexpr T min_mass = sizeof(T) == 4 ? FLT_MIN : DBL_MIN;
    if (!(v > 0 && isfinite(square) && isfinite(m) && m >= min_mass
          && isfinite(m + p.k * p.damping[i])
          && double(v) * cfl.dt * cfl.inverse_spacing < cfl.limit
          && cfl.stored_dt / sqrt(double(m)) * cfl.stored_inverse_spacing < cfl.limit))
        atomicExch(p.error, 1);
}

template<int Order, class T>
__device__ T difference(const T* u, size_t i, size_t n, size_t stride, bool wall) {
    const T a = i > 0 ? *(u - stride) : T{0};
    const T b = i + 1 < n ? u[stride] : T{0};
    const T near = (a - *u) + (b - *u);
    if constexpr (Order == 2) return near;
    const T ghost = wall ? -*u : T{0};
    const T c = i >= 2 ? *(u - 2 * stride) : ghost;
    const T d = i + 2 < n ? u[2 * stride] : ghost;
    const T far = (c - *u) + (d - *u);
    return (16 * near - far) / 12;
}

// Fix which product rounds first in a sum of products. Otherwise the
// compiler can contract opposite terms for individual and batched grids.
__device__ inline float product_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ inline double product_rn(double a, double b) { return __dmul_rn(a, b); }

template<int Order, class T>
__device__ __forceinline__ void advance_plane(Parameters<T> p, const T* __restrict__ current,
                                              T* __restrict__ old, const T* forcing,
                                              const T* previous = nullptr) {
    const size_t z = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (z >= p.nz) return;
    // The y dimension of the launch grid is capped at 65,535 blocks.
    for (size_t x = size_t(blockIdx.y) * blockDim.y + threadIdx.y; x < p.nx;
         x += size_t(blockDim.y) * gridDim.y) {
        if (p.fixed(x, z)) continue;
        const size_t i = x * p.nz + z;
        const T* u = current + i;
        const T lap = p.ix2 * difference<Order>(u, x, p.nx, p.nz, p.wall)
                    + product_rn(p.iz2, difference<Order>(u, z, p.nz, 1, p.wall));
        const T rhs = forcing ? lap + forcing[i] : lap;
        const T m = p.mass[i];
        // For a stored trajectory, write a fresh plane and retain u^(n-1).
        const T before = previous ? previous[i] : old[i];
        const T value = *u + (m * (*u - before) + product_rn(p.k2, rhs)) / (m + p.k * p.damping[i]);
        old[i] = value;
        p.validate(value);
    }
}

template<int Order, class T>
__global__ void propagate(Parameters<T> p, const T* __restrict__ current,
                          T* __restrict__ old, const T* forcing) {
    advance_plane<Order, T>(p, current, old, forcing);
}

// One ordered sparse writer handles coincident sources without floating atomics.
template<class T>
__device__ void add_sources(Parameters<T> p, T* field, const Stencil<T>* sources, size_t count,
                            const T* wavelet, size_t n) {
    const T signal = p.k2 * wavelet[n];
    for (size_t s = 0; s < count; ++s) {
        for (int j = 0; j < 4; ++j) {
            const auto i = sources[s].indices[j];
            if (p.fixed(i / p.nz, i % p.nz)) continue;
            field[i] += signal * sources[s].weights[j] / p.mass[i];
            p.validate(field[i]);
        }
    }
}

template<class T>
__device__ void interpolate(Parameters<T> p, const T* field, const Stencil<T>* receivers,
                            size_t r, T* out) {
    T value = 0;
    for (int j = 0; j < 4; ++j)
        value += receivers[r].weights[j] * field[receivers[r].indices[j]];
    out[r] = value;
    p.validate(value);
}

template<class T>
__global__ void inject(Parameters<T> p, T* field, const Stencil<T>* sources, size_t count,
                       const T* wavelet, size_t n) {
    add_sources(p, field, sources, count, wavelet, n);
}

template<class T>
__global__ void sample(Parameters<T> p, const T* field, const Stencil<T>* receivers,
                       size_t nr, T* out) {
    const size_t r = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (r < nr) interpolate(p, field, receivers, r, out);
}

// A single block can publish the sparse writes to all of its readers.
template<class T>
__global__ void acquire(Parameters<T> p, T* field, const Stencil<T>* sources, size_t count,
                        const T* wavelet, size_t n, const Stencil<T>* receivers, size_t nr, T* out) {
    if (!threadIdx.x) add_sources(p, field, sources, count, wavelet, n);
    __syncthreads();
    for (size_t r = threadIdx.x; r < nr; r += blockDim.x) interpolate(p, field, receivers, r, out);
}

template<class T>
struct Storage {
    Stream stream;
    Buffer<T> a, b, mass, damping, forcing, wavelet, traces, snapshots;
    Buffer<Stencil<T>> sources, receivers;
    Buffer<int> error;
};

template<class T>
class Workspace final : public detail::Device<T> {
    int id_{};
    std::unique_ptr<Storage<T>> buffers_;
    Parameters<T> p_;
    Stability cfl_;
    int order_;
    bool optimized_;
    size_t gathers_{};
    T *current_{}, *old_{};
    bool resident_{false};

    void launch(const T* forcing = nullptr) {
        const dim3 block = optimized_ ? dim3(32, 8) : dim3(16, 16);
        const dim3 grid((p_.nz + block.x - 1) / block.x,
                        std::min<size_t>(65535, (p_.nx + block.y - 1) / block.y));
        const auto step = order_ == 2 ? propagate<2,T> : propagate<4,T>;
        step<<<grid, block, 0, buffers_->stream.handle>>>(p_, current_, old_, forcing);
        check(cudaGetLastError(), "launch propagation");
        std::swap(current_, old_);
    }

public:
    Workspace(Scheme scheme, Execution execution, std::span<const T> damping, T ix2, T iz2, T k2)
        : order_(scheme.space_order), optimized_(execution == Execution::cuda) {
        check(cudaGetDevice(&id_), "select device");
        buffers_ = std::make_unique<Storage<T>>();
        auto& b = *buffers_;
        for (auto* field : {&b.a, &b.b, &b.mass, &b.damping}) field->allocate(damping.size());
        b.error.allocate(1);
        old_ = b.a.data;
        current_ = b.b.data;
        p_ = {scheme.grid.shape.nx, scheme.grid.shape.nz, ix2, iz2, k2, static_cast<T>(scheme.dt),
              scheme.boundary == Boundary::dirichlet, b.mass.data, b.damping.data, b.error.data};
        cfl_ = {scheme.dt, std::hypot((p_.nx - 1) / scheme.grid.extent_x,
                                     (p_.nz - 1) / scheme.grid.extent_z),
                std::sqrt(double(k2)), std::hypot(std::sqrt(double(ix2)), std::sqrt(double(iz2))),
                order_ == 2 ? 1.0 : std::sqrt(0.75)};
        Pending upload{b.stream.handle};
        b.damping.upload(damping, upload.stream);
        upload.finish();
    }

    ~Workspace() override {
        int previous{};
        const bool restore = cudaGetDevice(&previous) == cudaSuccess && previous != id_;
        if (restore) cudaSetDevice(id_);
        buffers_.reset();
        if (restore) cudaSetDevice(previous);
    }

    void reset() override { resident_ = false; }
    void differentiate(const FieldRequest<T>& request, FieldResult<T>& result) override;

    void advance(std::span<const T> mass, std::span<const T> previous,
                 std::span<const T> current, std::span<const T> forcing,
                 std::span<T> next) override {
        SelectDevice select(id_);
        auto& b = *buffers_;
        if (!forcing.empty() && !b.forcing.data) b.forcing.allocate(forcing.size());
        int bad{};
        const auto s = b.stream.handle;
        Pending work{s};
        if (!std::exchange(resident_, false)) {
            b.mass.upload(mass, s);
            b.a.upload(previous, s);
            b.b.upload(current, s);
            old_ = b.a.data;
            current_ = b.b.data;
        }
        if (!forcing.empty()) b.forcing.upload(forcing, s);
        b.error.clear(s);
        launch(forcing.empty() ? nullptr : b.forcing.data);
        check(cudaMemcpyAsync(next.data(), current_, next.size_bytes(), cudaMemcpyDeviceToHost, s),
              "download next field");
        b.error.download({&bad, 1}, s);
        work.finish();
        if (bad) throw std::overflow_error("Nonfinite CUDA wavefield");
        resident_ = true;
    }

    void configure(std::span<const Stencil<T>> sources, std::span<const Stencil<T>> receivers,
                   std::span<const T> wavelet, size_t gathers, size_t snapshot_values) override {
        auto& b = *buffers_;
        gathers_ = gathers;
        b.sources.allocate(sources.size());
        b.receivers.allocate(receivers.size());
        b.wavelet.allocate(wavelet.size());
        b.traces.allocate(gathers * wavelet.size() * receivers.size());
        b.snapshots.allocate(snapshot_values);
        Pending upload{b.stream.handle};
        b.sources.upload(sources, upload.stream);
        b.receivers.upload(receivers, upload.stream);
        b.wavelet.upload(wavelet, upload.stream);
        upload.finish();
    }

    void prepare(std::span<const T> velocity) override {
        SelectDevice select(id_);
        auto& b = *buffers_;
        const auto s = b.stream.handle;
        int bad{};
        Pending work{s};
        b.mass.upload(velocity, s);
        b.error.clear(s);
        material<<<(b.mass.size + 255) / 256, 256, 0, s>>>(b.mass.data, p_, cfl_);
        check(cudaGetLastError(), "launch material validation");
        b.error.download({&bad, 1}, s);
        work.finish();
        if (bad) throw std::invalid_argument("Invalid velocity, mass or CFL for CUDA propagation");
    }

    void run(std::span<const T> mass, ForwardResult<T>& result) override {
        SelectDevice select(id_);
        auto& b = *buffers_;
        const auto s = b.stream.handle;
        const auto nt = b.wavelet.size;
        const auto nr = result.traces.empty() ? 0 : b.receivers.size;
        const auto stride = std::max<size_t>(1, nt / 12);
        const size_t count = gathers_ == 1 ? b.sources.size : 1;
        int bad{};
        Pending work{s};
        // Optimised runs already validated the material on this stream.
        if (!mass.empty()) {
            b.mass.upload(mass, s);
            b.error.clear(s);
        }
        const auto bytes = b.mass.size * sizeof(T);
        if (nr) b.traces.clear(s);
        if (b.snapshots.size) b.snapshots.clear(s);
        for (size_t shot = 0; shot < gathers_; ++shot) {
            b.a.clear(s);
            b.b.clear(s);
            const bool save = b.snapshots.size && shot + 1 == gathers_;
            for (size_t n = 1; n + 1 < nt; ++n) {
                launch();
                auto* row = b.traces.data + (shot * nt + n) * nr;
                if (optimized_ && nr) {
                    acquire<<<1, 128, 0, s>>>(p_, current_, b.sources.data + shot, count,
                                            b.wavelet.data, n, b.receivers.data, nr, row);
                    check(cudaGetLastError(), "launch acquisition");
                } else {
                    inject<<<1, 1, 0, s>>>(p_, current_, b.sources.data + shot, count, b.wavelet.data, n);
                    check(cudaGetLastError(), "launch injection");
                    if (nr) {
                        sample<<<(nr + 127) / 128, 128, 0, s>>>(p_, current_, b.receivers.data, nr, row);
                        check(cudaGetLastError(), "launch sampling");
                    }
                }
                if (save && (n + 1) % stride == 0) {
                    T* frame = b.snapshots.data + ((n + 1) / stride) * b.mass.size;
                    check(cudaMemcpyAsync(frame, current_, bytes, cudaMemcpyDeviceToDevice, s),
                          "save snapshot");
                }
            }
        }
        if (nr) b.traces.download(result.traces, s);
        if (b.snapshots.size) {
            b.snapshots.download(result.snapshots, s);
            check(cudaMemcpyAsync(result.final_wavefield.data(), current_, bytes,
                                  cudaMemcpyDeviceToHost, s), "download last field");
        }
        b.error.download({&bad, 1}, s);
        work.finish();
        if (bad) throw std::overflow_error("Nonfinite CUDA wavefield or acquisition");
    }
};
#include "adjoint_cuda.cuh"
#include "batch_cuda.cuh"
}  // namespace

template<class T>
std::unique_ptr<detail::Ensemble<T>> detail::cuda_ensemble(const detail::Survey<T>& survey) {
    return std::make_unique<GpuEnsemble<T>>(survey);
}
template std::unique_ptr<detail::Ensemble<float>> detail::cuda_ensemble(const detail::Survey<float>&);
template std::unique_ptr<detail::Ensemble<double>> detail::cuda_ensemble(const detail::Survey<double>&);

CudaStatus cuda_status() {
    int id{};
    cudaDeviceProp device{};
    auto status = cudaGetDevice(&id);
    if (status == cudaSuccess) status = cudaGetDeviceProperties(&device, id);
    if (status != cudaSuccess) {
        cudaGetLastError();
        return {true, false, std::string("CUDA unavailable: ") + cudaGetErrorString(status)};
    }
    return {true, true, std::to_string(id) + " - " + device.name + " (sm_" +
            std::to_string(device.major) + std::to_string(device.minor) + ")"};
}

template<class T>
std::unique_ptr<detail::Device<T>> detail::Device<T>::create(
    Scheme scheme, Execution mode, std::span<const T> damping, T ix2, T iz2, T k2) {
    return std::make_unique<Workspace<T>>(scheme, mode, damping, ix2, iz2, k2);
}
template class detail::Device<float>;
template class detail::Device<double>;

}  // namespace wavesleuth
