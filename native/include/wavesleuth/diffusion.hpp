#pragma once

#include <wavesleuth/acoustic.hpp>
#include <wavesleuth/krylov.hpp>

namespace wavesleuth {

template<class T> class Diffusion;

// A fixed assembled stencil, with rows ordered by x then z.
template<class T>
class SparseDiffusion {
public:
    Shape2D shape() const { return shape_; }
    std::span<const std::size_t> offsets() const { return offsets_; }
    std::span<const std::size_t> columns() const { return columns_; }
    std::span<const T> values() const { return values_; }
    void apply(std::span<const T> x, std::span<T> y, int threads = 1) const;
private:
    friend class Diffusion<T>;
    explicit SparseDiffusion(Shape2D shape) : shape_(shape) {}
    Shape2D shape_;
    std::vector<std::size_t> offsets_, columns_;
    std::vector<T> values_;
};

// Each model sample is the centre of an equal-area control volume.
// Faces are shared by their two neighbours. Outer faces carry no flux.
template<class T>
class Diffusion {
public:
    Diffusion(Shape2D shape, double dx, double dz, std::span<const T> diffusivity);
    Shape2D shape() const { return shape_; }
    std::span<const T> x_faces() const { return wx_; }
    std::span<const T> z_faces() const { return wz_; }
    T degree(std::size_t i) const;

    // A = shift I + scale G^T D G. Spans must be disjoint.
    void apply(std::span<const T> x, std::span<T> y, T shift, T scale, int threads = 1) const;
    SparseDiffusion<T> assemble(T shift, T scale) const;

    // Proximal solve with shift = 1 and scale = tau. Jacobi PCG.
    CGResult<T> solve(std::span<const T> rhs, T tau, CGOptions options,
                      Execution path = Execution::reference, bool fused = true) const;
private:
    Shape2D shape_;
    std::vector<T> wx_, wz_;
    T max_degree_{};
    template<class F> void neighbours(std::size_t i, F visit) const;
};

extern template class SparseDiffusion<float>;
extern template class SparseDiffusion<double>;
extern template class Diffusion<float>;
extern template class Diffusion<double>;

}  // namespace wavesleuth
