#include <wavesleuth/material.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <cstdint>
#include <span>

namespace py = pybind11;

namespace {

py::array_t<float> squared_slowness(const py::array& velocity) {
    if (velocity.ndim() != 2) {
        throw py::value_error("velocity must have shape (nx, nz)");
    }
    if (!velocity.dtype().equal(py::dtype::of<float>())) {
        throw py::type_error("velocity must have native float32 dtype");
    }
    if (!(velocity.flags() & py::array::c_style) ||
        reinterpret_cast<std::uintptr_t>(velocity.data()) % alignof(float) != 0) {
        throw py::value_error("velocity must be aligned and C-contiguous");
    }

    const wavesleuth::Shape2D shape{static_cast<std::size_t>(velocity.shape(0)),
                                    static_cast<std::size_t>(velocity.shape(1))};
    const auto size = shape.size();
    py::array_t<float> result({velocity.shape(0), velocity.shape(1)});
    const std::span input(static_cast<const float*>(velocity.data()), size);
    const std::span output(result.mutable_data(), size);
    {
        // Both Python owners stay live. Only the borrowed spans cross into C++.
        py::gil_scoped_release release;
        wavesleuth::squared_slowness(shape, input, output);
    }
    return result;
}

}  // namespace

PYBIND11_MODULE(wavesleuth_native, module) {
    module.doc() = "WaveSleuth native CPU field operations";
    module.attr("backend") = "native";
    module.def("squared_slowness", &squared_slowness, py::arg("velocity").noconvert(),
               "Return a new squared slowness field from a borrowed float32 (nx, nz) array.");
}
