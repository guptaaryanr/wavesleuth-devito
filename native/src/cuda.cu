#include "device.hpp"
#include "objective.hpp"

#include <cuda_runtime.h>
#ifdef WAVESLEUTH_CUDA_GUARDS
#include "cuda_guards.cuh"
#endif

#include <algorithm>
#include <chrono>
#include <cfloat>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace wavesleuth {
namespace {

void check(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("CUDA ") + operation + ": " + cudaGetErrorString(status));
}

using std::size_t;
using detail::Stencil;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "create timing event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
};

struct Timing {
    Event point[5];
    detail::CudaProfile& profile;
    explicit Timing(detail::CudaProfile& report) : profile(report) {}
    void mark(int i, cudaStream_t stream) {
        check(cudaEventRecord(point[i].value, stream), "record timing event");
    }
    void report() const {
        int i = 0;
        for (float* duration : {&profile.upload_ms, &profile.reset_ms, &profile.steps_ms,
                                &profile.download_ms}) {
            check(cudaEventElapsedTime(duration, point[i].value, point[i+1].value), "time stream");
            ++i;
        }
    }
};

struct Stream {
    cudaStream_t handle{};
    Stream() { check(cudaStreamCreateWithFlags(&handle, cudaStreamNonBlocking), "create stream"); }
    Stream(const Stream&) = delete;
    ~Stream() { cudaStreamDestroy(handle); }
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

// Never unwind past borrowed host spans while a copy might still use them.
struct Pending {
    cudaStream_t stream;
    void finish() {
        check(cudaStreamSynchronize(stream), "complete stream");
        stream = nullptr;
    }
    ~Pending() { if (stream) cudaStreamSynchronize(stream); }
};

template<class T>
struct Buffer {
    T* data{};
    size_t size{};
    Buffer() = default;
    Buffer(const Buffer&) = delete;
    ~Buffer() {
        if (!data) return;
#ifdef WAVESLEUTH_CUDA_GUARDS
        cuda_guards::release(data, size * sizeof(T));
#else
        cudaFree(data);
#endif
    }
    void allocate(size_t n) {
        if (n > std::numeric_limits<size_t>::max() / sizeof(T))
            throw std::overflow_error("CUDA allocation size overflows");
#ifdef WAVESLEUTH_CUDA_GUARDS
        if (n) check(cuda_guards::allocate(data, n * sizeof(T)), "allocate guarded device buffer");
#else
        if (n) check(cudaMalloc(&data, n * sizeof(T)), "allocate device buffer");
#endif
        size = n;
    }
    void upload(std::span<const T> values, cudaStream_t s) const {
        check(cudaMemcpyAsync(data, values.data(), values.size_bytes(), cudaMemcpyHostToDevice, s),
              "upload");
    }
    void download(std::span<T> values, cudaStream_t s) const {
        check(cudaMemcpyAsync(values.data(), data, values.size_bytes(), cudaMemcpyDeviceToHost, s),
              "download");
    }
    void clear(cudaStream_t s) const {
#ifdef WAVESLEUTH_CUDA_GUARDS
        if (std::is_floating_point_v<T> && cuda_guards::fault("skip-clear")) return;
#endif
        check(cudaMemsetAsync(data, 0, size * sizeof(T), s), "zero device buffer");
    }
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

template<int Order, class T, bool Tiled, bool Transposed>
__device__ __forceinline__ void advance_tile(Parameters<T> p, const T* __restrict__ current,
                                             T* __restrict__ old, const T* forcing,
                                             const T* previous = nullptr) {
    constexpr unsigned radius = Order / 2;
    const unsigned tz = Transposed ? threadIdx.y : threadIdx.x;
    const unsigned tx = Transposed ? threadIdx.x : threadIdx.y;
    const unsigned bz = Transposed ? blockDim.y : blockDim.x;
    const unsigned bx = Transposed ? blockDim.x : blockDim.y;
    const size_t z0 = size_t(blockIdx.x) * bz;
    const size_t z = z0 + tz;
    extern __shared__ double shared[];
    T* tile = reinterpret_cast<T*>(shared);
    const unsigned pitch = bz + 2 * radius;
    for (size_t x0 = size_t(blockIdx.y) * bx; x0 < p.nx; x0 += size_t(bx) * gridDim.y) {
        if constexpr (Tiled) {
            // Even inactive lanes load halo values and reach both barriers.
            // Finish reading the previous tile before reusing it on tall grids.
            if (x0 != size_t(blockIdx.y) * bx) __syncthreads();
            for (unsigned row = tx; row < bx + 2 * radius; row += bx) {
                const size_t gx = x0 + row - radius;
                for (unsigned col = tz; col < pitch; col += bz) {
                    const size_t gz = z0 + col - radius;
                    tile[row * pitch + col] = gx < p.nx && gz < p.nz
                        ? current[gx * p.nz + gz] : T{0};
                }
            }
            __syncthreads();
        }
        const size_t x = x0 + tx;
        if (x >= p.nx || z >= p.nz) continue;
        if (p.fixed(x, z)) continue;
        const size_t i = x * p.nz + z;
        const T* u = Tiled ? tile + (tx + radius) * pitch + tz + radius : current + i;
        const T lap = p.ix2 * difference<Order>(u, x, p.nx, Tiled ? pitch : p.nz, p.wall)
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

template<int Order, class T, bool Tiled = false, bool Transposed = false>
__global__ void propagate(Parameters<T> p, const T* __restrict__ current,
                          T* __restrict__ old, const T* forcing) {
    advance_tile<Order, T, Tiled, Transposed>(p, current, old, forcing);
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
    detail::Launch launch_;
    std::unique_ptr<Timing> timing_;
    double allocation_ms_{};
    size_t gathers_{};
    T *current_{}, *old_{};
    bool resident_{false};

    auto kernel() const {
        if (launch_.tile) return order_ == 2 ? propagate<2,T,true> : propagate<4,T,true>;
        if (launch_.transpose)
            return order_ == 2 ? propagate<2,T,false,true> : propagate<4,T,false,true>;
        return order_ == 2 ? propagate<2,T> : propagate<4,T>;
    }

    unsigned shared_bytes() const {
        return launch_.tile ? (launch_.z + order_) * (launch_.x + order_) * sizeof(T) : 0;
    }

    void launch(const T* forcing = nullptr) {
        const auto [z, x, transpose, tile, fuse] = launch_;
        const dim3 block = transpose ? dim3(x, z) : dim3(z, x);
        const dim3 grid((p_.nz + z - 1) / z,
                        std::min<size_t>(65535, (p_.nx + x - 1) / x));
        const auto stream = buffers_->stream.handle;
        const auto step = kernel();
        step<<<grid, block, shared_bytes(), stream>>>(p_, current_, old_, forcing);
        check(cudaGetLastError(), "launch propagation");
        std::swap(current_, old_);
    }

public:
    Workspace(Scheme scheme, Execution execution, std::span<const T> damping, T ix2, T iz2, T k2)
        : order_(scheme.space_order) {
        if (execution == Execution::cuda) launch_ = {32, 8, false, false, true};
        check(cudaGetDevice(&id_), "select device");
        buffers_ = std::make_unique<Storage<T>>();
        auto& b = *buffers_;
        const auto start = Clock::now();
        for (auto* field : {&b.a, &b.b, &b.mass, &b.damping}) field->allocate(damping.size());
        b.error.allocate(1);
        allocation_ms_ = elapsed(start);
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
        timing_.reset();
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
        const auto start = Clock::now();
        b.sources.allocate(sources.size());
        b.receivers.allocate(receivers.size());
        b.wavelet.allocate(wavelet.size());
        b.traces.allocate(gathers * wavelet.size() * receivers.size());
        b.snapshots.allocate(snapshot_values);
        allocation_ms_ += elapsed(start);
        Pending upload{b.stream.handle};
        b.sources.upload(sources, upload.stream);
        b.receivers.upload(receivers, upload.stream);
        b.wavelet.upload(wavelet, upload.stream);
        upload.finish();
    }

    void measure(detail::Launch choice, detail::CudaProfile& report) override {
        SelectDevice select(id_);
        launch_ = choice;
        timing_ = std::make_unique<Timing>(report);
        const auto& b = *buffers_;
        report.bytes = sizeof(T) * (4 * b.mass.size + b.wavelet.size + b.traces.size + b.snapshots.size)
                     + sizeof(Stencil<T>) * (b.sources.size + b.receivers.size) + sizeof(int);
        report.allocation_ms = allocation_ms_;
        const auto step = kernel();
        cudaFuncAttributes info{};
        check(cudaFuncGetAttributes(&info, step), "query kernel resources");
        report.registers = info.numRegs;
        report.local_bytes = info.localSizeBytes;
        report.shared_bytes = shared_bytes();
        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&report.blocks_per_sm, step,
              choice.x * choice.z, shared_bytes()), "query occupancy");
    }

    void prepare(std::span<const T> velocity) override {
        SelectDevice select(id_);
        auto& b = *buffers_;
        const auto s = b.stream.handle;
        int bad{};
        Pending work{s};
        if (timing_) timing_->mark(0, s);
        b.mass.upload(velocity, s);
        if (timing_) timing_->mark(1, s);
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
            if (timing_) timing_->mark(0, s);
            b.mass.upload(mass, s);
            if (timing_) timing_->mark(1, s);
            b.error.clear(s);
        }
        const auto bytes = b.mass.size * sizeof(T);
        if (nr) b.traces.clear(s);
        if (b.snapshots.size) b.snapshots.clear(s);
        for (size_t shot = 0; shot < gathers_; ++shot) {
            b.a.clear(s);
            b.b.clear(s);
            if (timing_ && !shot) timing_->mark(2, s);
            const bool save = b.snapshots.size && shot + 1 == gathers_;
            for (size_t n = 1; n + 1 < nt; ++n) {
                launch();
                auto* row = b.traces.data + (shot * nt + n) * nr;
                if (launch_.fuse && nr) {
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
        if (timing_) timing_->mark(3, s);
        if (nr) b.traces.download(result.traces, s);
        if (b.snapshots.size) {
            b.snapshots.download(result.snapshots, s);
            check(cudaMemcpyAsync(result.final_wavefield.data(), current_, bytes,
                                  cudaMemcpyDeviceToHost, s), "download last field");
        }
        b.error.download({&bad, 1}, s);
        if (timing_) {
            timing_->mark(4, s);
            const auto start = Clock::now();
            work.finish();
            timing_->profile.wait_ms = elapsed(start);
            timing_->report();
        } else {
            work.finish();
        }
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
