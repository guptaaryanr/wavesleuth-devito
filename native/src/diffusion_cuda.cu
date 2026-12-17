#include "diffusion_cuda.hpp"
#include "cuda_resources.cuh"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace wavesleuth::detail {
namespace {

using cuda_detail::Buffer;
using cuda_detail::check;
using std::size_t;
constexpr unsigned width = 256;

template<class T>
struct Faces {
    const T *wx, *wz;
    size_t n, nz;
    T tau;

    // Match the serial flux order. Using the same weight from either
    // side of a face gives a symmetric operator including the edges.
    template<bool Diagonal>
    __device__ T evaluate(const T* v, size_t i) const {
        if (tau == 0) return Diagonal ? T{1} : v[i];
        T sum{};
        const auto add = [&](size_t j, T w) {
            if constexpr (Diagonal) sum += w;
            // Disconnected cells never exchange flux. They may differ
            // by more than the maximum finite value of the field type.
            else if (w != T{}) sum += (tau*w)*(v[i]-v[j]);
        };
        if (i >= nz) add(i-nz, wx[i-nz]);
        if (i%nz) add(i-1, wz[i-1]);
        if (i%nz+1 < nz) add(i+1, wz[i]);
        if (i+nz < n) add(i+nz, wx[i]);
        if constexpr (Diagonal) return T{1} + tau*sum;
        else return v[i] + sum;
    }
};

// Zero-filled tail lanes participate in every shuffle and barrier.
__device__ double warp_sum(double value) {
    for (int offset = 16; offset; offset /= 2)
        value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

__device__ double block_sum(double value) {
    __shared__ double sums[width/32];
    const unsigned t = threadIdx.x;
    value = warp_sum(value);
    if (t%32 == 0) sums[t/32] = value;
    __syncthreads();
    value = t < width/32 ? sums[t] : 0.;
    __syncthreads();  // The next reduction can reuse sums after all reads.
    return t < 32 ? warp_sum(value) : 0.;
}

template<class T, bool Fused>
__global__ void stencil_product(Faces<T> a, const T* p, T* q, double* partial) {
    double sum = 0;
    for (size_t i = blockIdx.x*width+threadIdx.x; i < a.n; i += gridDim.x*width) {
        const T value = a.template evaluate<false>(p, i);
        q[i] = value;
        if constexpr (Fused) sum += double(p[i])*value;
    }
    if constexpr (Fused) {
        sum = block_sum(sum);
        if (!threadIdx.x) partial[blockIdx.x] = sum;
    }
}

template<class T>
__global__ void separate_product(size_t n, const T* p, const T* q, double* partial) {
    double sum = 0;
    for (size_t i = blockIdx.x*width+threadIdx.x; i < n; i += gridDim.x*width)
        sum += double(p[i])*q[i];
    sum = block_sum(sum);
    if (!threadIdx.x) partial[blockIdx.x] = sum;
}

__global__ void step_length(unsigned blocks, double* partial, double rho) {
    double total = 0;
    for (unsigned j = threadIdx.x; j < blocks; j += width) total += partial[j];
    total = block_sum(total);
    // Zero signals breakdown to the update kernel.
    if (!threadIdx.x) partial[0] = total > 0 ? rho/total : 0.;
}

struct Products {
    double squared, rho;
    int moved, bad;
};

__device__ void store_products(Products* out, Products local) {
    const double squared = block_sum(local.squared);
    const double rho = block_sum(local.rho);
    const int moved = __syncthreads_or(local.moved);
    const int bad = __syncthreads_or(local.bad);
    if (!threadIdx.x) out[blockIdx.x] = {squared, rho, moved, bad};
}

__global__ void collect(unsigned blocks, Products* partial) {
    Products local{};
    for (unsigned j = threadIdx.x; j < blocks; j += width) {
        const auto s = partial[j];
        local.squared += s.squared;
        local.rho += s.rho;
        local.moved |= s.moved;
        local.bad |= s.bad;
    }
    store_products(partial, local);
}

template<class T>
__global__ void residual(Faces<T> a, const T* rhs, const T* x, T* inv, T* r, T* p,
                         Products* partial, bool initial) {
    Products local{};
    for (size_t i = blockIdx.x*width+threadIdx.x; i < a.n; i += gridDim.x*width) {
        if (initial) inv[i] = T{1}/a.template evaluate<true>(nullptr, i);
        const T value = initial ? rhs[i] : rhs[i]-a.template evaluate<false>(x, i);
        r[i] = value;
        p[i] = inv[i]*value;
        local.squared += double(value)*value;
        local.rho += double(value)*p[i];
    }
    store_products(partial, local);
}

template<class T>
__global__ void update(size_t n, const double* step, const T* inv, const T* p, const T* q,
                       T* r, const T* x, T* trial, Products* partial) {
    const double alpha = step[0];
    Products local{};
    local.bad = !(alpha > 0 && isfinite(alpha));
    for (size_t i = blockIdx.x*width+threadIdx.x; i < n; i += gridDim.x*width) {
        const T next = T(x[i] + alpha*p[i]);
        const T value = T(r[i] - alpha*q[i]);
        trial[i] = next;
        r[i] = value;
        local.bad |= !isfinite(value) || !isfinite(next);
        local.moved |= next != x[i];
        local.squared += double(value)*value;
        local.rho += double(value)*(inv[i]*value);
    }
    store_products(partial, local);
}

template<class T>
__global__ void direction(size_t n, const T* inv, const T* r, double beta, T* p) {
    for (size_t i = blockIdx.x*width+threadIdx.x; i < n; i += gridDim.x*width)
        p[i] = T(inv[i]*r[i] + beta*p[i]);
}

}  // namespace

template<class T>
CGResult<T> cuda_diffuse(Shape2D shape, std::span<const T> wx, std::span<const T> wz,
                         T tau, std::span<const T> rhs, CGOptions options, bool fused) {
    const size_t n = shape.size();
    const auto blocks = unsigned(std::min<size_t>(2048, 1+(n-1)/width));
    CGResult<T> result;
    result.x.resize(n);
    cuda_detail::Stream owner;
    const auto stream = owner.handle;
    Buffer<T> bx, bz, b, inv, r, p, q, x, trial;
    for (auto* v : {&bx, &bz, &b, &inv, &r, &p, &q, &x, &trial}) v->allocate(n);
    Buffer<double> dots;
    Buffer<Products> partial;
    dots.allocate(blocks);
    partial.allocate(blocks);
    Products sums{};
    cuda_detail::Pending work{stream};
    bx.upload(wx, stream);
    bz.upload(wz, stream);
    b.upload(rhs, stream);
    x.clear(stream);
    const Faces<T> a{bx.data, bz.data, n, shape.nz, tau};

    // Only the first partial is needed on the host after the final block.
    auto read = [&]() {
        collect<<<1, width, 0, stream>>>(blocks, partial.data);
        check(cudaGetLastError(), "reduce residuals");
        partial.download({&sums, 1}, stream);
        check(cudaStreamSynchronize(stream), "read residuals");
        if (std::isnormal(sums.squared)) return std::sqrt(sums.squared);
        // For exceptional ranges, reuse the host result buffer to take
        // the scaled norm. Squaring an FP64 residual can round to zero.
        r.download(result.x, stream);
        check(cudaStreamSynchronize(stream), "read residual for scaled norm");
        return norm<T>(result.x);
    };
    auto refresh = [&](bool initial) {
        residual<<<blocks, width, 0, stream>>>(a, b.data, x.data, inv.data, r.data,
                                               p.data, partial.data, initial);
        check(cudaGetLastError(), "compute explicit residual");
        result.true_residual = read();
        if (!initial) ++result.applications;
    };
    refresh(true);
    if (!std::isfinite(result.true_residual)) throw std::invalid_argument("Nonfinite right hand side norm");
    result.residuals.push_back(result.true_residual);
    const double target = std::max(options.atol, options.rtol*result.true_residual);
    result.status = result.true_residual <= target ? "converged" : "iteration_limit";
    for (size_t k = 0; k < options.max_iterations && result.true_residual > target; ++k) {
        const double rho = sums.rho;
        result.status = "breakdown";
        if (!(rho > 0 && std::isfinite(rho))) break;
        if (fused) {
            stencil_product<T, true><<<blocks, width, 0, stream>>>(a, p.data, q.data, dots.data);
        } else {
            stencil_product<T, false><<<blocks, width, 0, stream>>>(a, p.data, q.data, dots.data);
            check(cudaGetLastError(), "apply implicit face stencil");
            separate_product<<<blocks, width, 0, stream>>>(n, p.data, q.data, dots.data);
        }
        check(cudaGetLastError(), "form curvature products");
        ++result.applications;
        step_length<<<1, width, 0, stream>>>(blocks, dots.data, rho);
        check(cudaGetLastError(), "reduce curvature");
        update<<<blocks, width, 0, stream>>>(n, dots.data, inv.data, p.data, q.data,
                                              r.data, x.data, trial.data, partial.data);
        check(cudaGetLastError(), "update PCG iterate");
        const double recursive = read();
        if (sums.bad) break;
        std::swap(x.data, trial.data);
        result.residuals.push_back(recursive);
        if (!std::isfinite(recursive)) break;

        const bool stalled = !sums.moved;
        if (recursive <= target || stalled || k+1 == options.max_iterations) {
            refresh(false);
            if (!std::isfinite(result.true_residual)) break;
            if (result.true_residual <= target) result.status = "converged";
            else if (stalled) result.status = "stagnation";
            else if (k+1 == options.max_iterations) result.status = "iteration_limit";
            else {
                ++result.restarts;
                continue;  // The explicit residual kernel also resets p.
            }
            break;
        }
        const double beta = sums.rho/rho;
        if (!std::isfinite(beta)) break;
        direction<<<blocks, width, 0, stream>>>(n, inv.data, r.data, beta, p.data);
        check(cudaGetLastError(), "update PCG direction");
    }
    if (result.status == "breakdown" && result.residuals.size() > 1) refresh(false);
    x.download(result.x, stream);
    work.finish();
    return result;
}

template CGResult<float> cuda_diffuse<float>(Shape2D, std::span<const float>, std::span<const float>,
                                             float, std::span<const float>, CGOptions, bool);
template CGResult<double> cuda_diffuse<double>(Shape2D, std::span<const double>, std::span<const double>,
                                               double, std::span<const double>, CGOptions, bool);

}  // namespace wavesleuth::detail
