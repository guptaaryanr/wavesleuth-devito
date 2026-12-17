#include <wavesleuth/krylov.hpp>
#include <pybind11/numpy.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace py = pybind11;

namespace {
using namespace wavesleuth;

template<class T>
using Array = py::array_t<T, py::array::c_style>;

template<class T>
std::span<const T> vector_view(const Array<T>& x) {
    if (x.ndim() != 1 || reinterpret_cast<std::uintptr_t>(x.data()) % alignof(T))
        throw py::value_error("Expected an aligned vector");
    return {x.data(), std::size_t(x.size())};
}

// Dense actions and full iterate histories are only for small reference
// systems. Imaging and diffusion call the same native solver with stencils.
template<class T>
py::dict dense_cg(const Array<T>& matrix, const Array<T>& rhs, bool jacobi,
                  double rtol, double atol, std::size_t limit, int threads, bool record) {
    const auto b = vector_view(rhs);
    const auto n = b.size();
    if (matrix.ndim() != 2 || matrix.shape(0) != rhs.size() || matrix.shape(1) != rhs.size() ||
        reinterpret_cast<std::uintptr_t>(matrix.data()) % alignof(T))
        throw py::value_error("Expected an aligned square matrix matching rhs");
    const T* a = matrix.data();
    std::vector<T> iterates, residuals, directions;
    CGResult<T> result;
    {
        py::gil_scoped_release release;
        for (std::size_t i = 0; i < n; ++i) {
            if (jacobi && !(a[i*n+i] > 0)) throw std::invalid_argument("Jacobi needs positive diagonal");
            for (std::size_t j = 0; j <= i; ++j)
                if (!std::isfinite(a[i*n+j]) || a[i*n+j] != a[j*n+i])
                    throw std::invalid_argument("Expected a finite symmetric matrix");
        }
        LinearMap<T> apply = [=](auto x, auto y) {
            for (std::size_t i = 0; i < n; ++i) {
                T sum = 0;
                for (std::size_t j = 0; j < n; ++j) sum += a[i*n+j]*x[j];
                y[i] = sum;
            }
        };
        LinearMap<T> inverse;
        if (jacobi) inverse = [=](auto r, auto z) {
            for (std::size_t i = 0; i < n; ++i) z[i] = r[i]/a[i*n+i];
        };
        CGObserver<T> observe;
        if (record) observe = [&](auto x, auto r, auto p) {
            iterates.insert(iterates.end(), x.begin(), x.end());
            residuals.insert(residuals.end(), r.begin(), r.end());
            directions.insert(directions.end(), p.begin(), p.end());
        };
        result = conjugate_gradient<T>(apply, b, {limit, rtol, atol, threads}, inverse, observe);
    }
    using namespace py::literals;
    const py::ssize_t steps = result.residuals.size()-1;
    py::dict out("x"_a=Array<T>(rhs.size(), result.x.data()), "status"_a=result.status,
                 "residuals"_a=result.residuals, "true_residual"_a=result.true_residual,
                 "applications"_a=result.applications, "restarts"_a=result.restarts);
    if (record) {
        out["iterates"] = Array<T>({steps, rhs.size()}, iterates.data());
        out["residual_vectors"] = Array<T>({steps, rhs.size()}, residuals.data());
        out["directions"] = Array<T>({steps, rhs.size()}, directions.data());
    }
    return out;
}

template<class T>
void bind_precision(py::module_& m) {
    m.def("dot", [](const Array<T>& x, const Array<T>& y, int threads) {
        const auto left = vector_view(x), right = vector_view(y);
        py::gil_scoped_release release;
        return dot<T>(left, right, threads);
    }, py::arg("x").noconvert(), py::arg("y").noconvert(), py::kw_only(), py::arg("threads")=1,
       "Inner product of two contiguous vectors with double accumulation.");
    m.def("dense_cg", &dense_cg<T>, py::arg("matrix").noconvert(), py::arg("rhs").noconvert(),
          py::kw_only(), py::arg("jacobi")=false, py::arg("rtol")=1.e-6, py::arg("atol")=0.,
          py::arg("max_iterations")=100, py::arg("threads")=1, py::arg("record")=false,
          "Check the matrix-free CG solver on a small dense SPD system.");
}
}  // namespace

void bind_krylov(py::module_& module) {
    bind_precision<float>(module);
    bind_precision<double>(module);
}
