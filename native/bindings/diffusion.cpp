#include "arrays.hpp"
#include <wavesleuth/diffusion.hpp>
#include <pybind11/stl.h>

namespace py = pybind11;
namespace {
using namespace wavesleuth;

template<class T, class Operator, class... Args>
py::array product(const Operator& op, const py::array& field, Args... args) {
    const auto x = bindings::view<T>(field, op.shape());
    py::array_t<T> result({field.shape(0), field.shape(1)});
    std::span y(result.mutable_data(), x.size());
    py::gil_scoped_release release;
    op.apply(x, y, args...);
    return result;
}

template<class T>
py::array_t<T> copy_array(std::span<const T> x) {
    return py::array_t<T>(x.size(), x.data());
}

template<class T>
void bind_precision(py::module_& module, const char* name, const char* sparse) {
    using Operator = Diffusion<T>;
    using Matrix = SparseDiffusion<T>;
    py::class_<Matrix>(module, sparse)
        .def("apply", [](const Matrix& a, const py::array& x, int threads) {
            return product<T>(a, x, threads);
        }, py::arg("x").noconvert(), py::kw_only(), py::arg("threads")=1)
        .def("csr", [](const Matrix& a) {
            return py::make_tuple(copy_array(a.values()), copy_array(a.columns()), copy_array(a.offsets()));
        }, "Copy the values, column indices and row offsets.");
    py::class_<Operator>(module, name)
        .def(py::init([](const py::array& d, double dx, double dz) {
            if (d.ndim() != 2) throw py::value_error("Expected a diffusivity grid");
            Shape2D shape{std::size_t(d.shape(0)), std::size_t(d.shape(1))};
            auto data = bindings::view<T>(d, shape);
            py::gil_scoped_release release;
            return Operator(shape, dx, dz, data);
        }), py::arg("diffusivity").noconvert(), py::arg("dx"), py::arg("dz"))
        .def("apply", [](const Operator& a, const py::array& x, T shift, T scale, int threads) {
            return product<T>(a, x, shift, scale, threads);
        }, py::arg("x").noconvert(), py::kw_only(), py::arg("shift")=0, py::arg("scale")=1,
           py::arg("threads")=1, "Apply shift I + scale G^T D G with zero exterior flux.")
        .def("assemble", &Operator::assemble, py::kw_only(), py::arg("shift")=0, py::arg("scale")=1,
             py::call_guard<py::gil_scoped_release>())
        .def("solve", [](const Operator& a, const py::array& rhs, T tau, const std::string& execution,
                         bool fused, double rtol, double atol, std::size_t limit, int threads) {
            Execution path = Execution::reference;
            if (execution == "openmp") path = Execution::openmp;
            else if (execution == "cuda") path = Execution::cuda;
            else if (execution != "native") throw py::value_error("Unknown diffusion backend");
            const auto b = bindings::view<T>(rhs, a.shape());
            CGResult<T> result;
            {
                py::gil_scoped_release release;
                result = a.solve(b, tau, {limit, rtol, atol, threads}, path, fused);
            }
            using namespace py::literals;
            return py::dict("x"_a=bindings::take(std::move(result.x), {rhs.shape(0), rhs.shape(1)}),
                            "residuals"_a=result.residuals, "true_residual"_a=result.true_residual,
                            "status"_a=result.status, "applications"_a=result.applications,
                            "restarts"_a=result.restarts);
        }, py::arg("rhs").noconvert(), py::arg("tau"), py::kw_only(), py::arg("execution")="native",
           py::arg("fused")=true, py::arg("rtol")=1.e-6, py::arg("atol")=0., py::arg("max_iterations")=100,
           py::arg("threads")=1, "Solve (I + tau G^T D G) x = rhs by Jacobi PCG.");
}
}  // namespace

void bind_diffusion(py::module_& module) {
    bind_precision<float>(module, "Diffusion32", "SparseDiffusion32");
    bind_precision<double>(module, "Diffusion64", "SparseDiffusion64");
}
