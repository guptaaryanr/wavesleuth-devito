#pragma once

#include <wavesleuth/material.hpp>
#include <pybind11/numpy.h>
#include <cstdint>
#include <memory>
#include <vector>

namespace wavesleuth::bindings {

namespace py = pybind11;

template<class Real>
std::span<const Real> view(const py::array& velocity, Shape2D shape) {
    if (velocity.ndim() != 2 || static_cast<std::size_t>(velocity.shape(0)) != shape.nx ||
        static_cast<std::size_t>(velocity.shape(1)) != shape.nz) {
        throw py::value_error("Input field must match grid shape (nx, nz)");
    }
    if (!velocity.dtype().equal(py::dtype::of<Real>())) {
        throw py::type_error("Field dtype must match native field precision");
    }
    if (!(velocity.flags() & py::array::c_style) ||
        reinterpret_cast<std::uintptr_t>(velocity.data()) % alignof(Real) != 0) {
        throw py::value_error("Field must be aligned and C-contiguous");
    }
    return {static_cast<const Real*>(velocity.data()), shape.size()};
}

// Each NumPy base capsule owns one moved vector. No workspace pointers escape.
template<class Real>
py::array_t<Real> take(std::vector<Real>&& values, std::vector<py::ssize_t> shape) {
    auto owner = std::make_unique<std::vector<Real>>(std::move(values));
    py::capsule base(owner.get(), [](void* p) { delete static_cast<std::vector<Real>*>(p); });
    auto* storage = owner.release();
    return py::array_t<Real>(shape, storage->data(), base);
}

}  // namespace wavesleuth::bindings
