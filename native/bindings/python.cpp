#include <wavesleuth/acoustic.hpp>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace py = pybind11;

namespace {

using namespace wavesleuth;

template<class Real>
std::span<const Real> view(const py::array& velocity, Shape2D shape) {
    if (velocity.ndim() != 2 || static_cast<std::size_t>(velocity.shape(0)) != shape.nx ||
        static_cast<std::size_t>(velocity.shape(1)) != shape.nz) {
        throw py::value_error("velocity must match grid shape (nx, nz)");
    }
    if (!velocity.dtype().equal(py::dtype::of<Real>())) {
        throw py::type_error("velocity dtype must match native field precision");
    }
    if (!(velocity.flags() & py::array::c_style) ||
        reinterpret_cast<std::uintptr_t>(velocity.data()) % alignof(Real) != 0) {
        throw py::value_error("velocity must be aligned and C-contiguous");
    }
    return {static_cast<const Real*>(velocity.data()), shape.size()};
}

py::array_t<float> material(const py::array& velocity) {
    if (velocity.ndim() != 2) throw py::value_error("velocity must have shape (nx, nz)");
    const Shape2D shape{static_cast<std::size_t>(velocity.shape(0)),
                        static_cast<std::size_t>(velocity.shape(1))};
    const auto input = view<float>(velocity, shape);
    py::array_t<float> result({velocity.shape(0), velocity.shape(1)});
    const std::span output(result.mutable_data(), input.size());
    {
        py::gil_scoped_release release;
        squared_slowness(shape, input, output);
    }
    return result;
}

// Each NumPy base capsule owns one moved vector. No workspace pointers escape.
template<class Real>
py::array_t<Real> take(std::vector<Real>&& values, std::vector<py::ssize_t> shape) {
    auto owner = std::make_unique<std::vector<Real>>(std::move(values));
    py::capsule base(owner.get(), [](void* p) { delete static_cast<std::vector<Real>*>(p); });
    auto* storage = owner.release();
    return py::array_t<Real>(shape, storage->data(), base);
}

using Coordinates = std::vector<std::array<double, 2>>;

std::vector<Point> points(const Coordinates& coords) {
    std::vector<Point> result;
    result.reserve(coords.size());
    for (const auto& p : coords) result.push_back({p[0], p[1]});
    return result;
}

template<class Real>
struct BoundSolver {
    BoundSolver(ForwardConfig config, Execution execution) : solver(std::move(config), execution) {}

    ForwardSolver<Real> solver;
    std::mutex workspace;
    std::atomic<std::int64_t> last_run_ns{0};

    py::tuple propagate(const py::array& velocity) {
        const auto& cfg = solver.config();
        const auto shape = cfg.scheme.grid.shape;
        const auto input = view<Real>(velocity, shape);
        ForwardResult<Real> result;
        {
            // Release before waiting on the lock. Keep both Python owners live.
            py::gil_scoped_release release;
            std::lock_guard lock(workspace);
            using Clock = std::chrono::steady_clock;
            const auto start = Clock::now();
            solver.run(input, result);
            last_run_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        }
        const auto count = static_cast<py::ssize_t>(solver.gathers());
        const auto nt = static_cast<py::ssize_t>(cfg.nt);
        const auto nr = static_cast<py::ssize_t>(cfg.acquisition.receivers.size());
        auto traces = take(std::move(result.traces), {count, nt, nr});
        if (!cfg.save_wavefield) return py::make_tuple(traces, py::none(), py::none());
        const auto frames = static_cast<py::ssize_t>(result.snapshots.size() / shape.size());
        const auto nx = velocity.shape(0), nz = velocity.shape(1);
        return py::make_tuple(traces, take(std::move(result.final_wavefield), {nx, nz}),
                              take(std::move(result.snapshots), {frames, nx, nz}));
    }
};

template<class Real>
void bind_solver(py::module_& module, const char* name) {
    using Binding = BoundSolver<Real>;
    py::class_<Binding>(module, name)
        .def(py::init([](std::array<std::size_t, 2> shape, std::array<double, 2> extent,
                         double dt, std::size_t nt, int space_order, double frequency,
                         const Coordinates& sources, const Coordinates& receivers,
                         const std::string& shot_mode, const std::string& boundary,
                         std::size_t sponge_width, double sponge_strength, bool save_wavefield,
                         const std::string& execution) {
            Execution path = Execution::reference;
            if (execution == "optimized") path = Execution::optimized;
            else if (execution == "openmp") path = Execution::openmp;
            else if (execution == "cuda-baseline") path = Execution::cuda_baseline;
            else if (execution == "cuda") path = Execution::cuda;
            else if (execution != "native") throw py::value_error("Invalid execution mode");
            Boundary edges = Boundary::zero_exterior;
            if (boundary == "sponge") edges = Boundary::sponge;
            else if (boundary == "dirichlet") edges = Boundary::dirichlet;
            else if (boundary != "none") throw py::value_error("Invalid boundary");
            ShotMode mode = ShotMode::simultaneous;
            if (shot_mode == "sequential") mode = ShotMode::sequential;
            else if (shot_mode != "simultaneous") throw py::value_error("Invalid shot mode");
            const Grid2D grid{{shape[0], shape[1]}, extent[0], extent[1]};
            const Scheme scheme{grid, dt, space_order, edges, sponge_width, sponge_strength};
            return std::make_unique<Binding>(ForwardConfig{
                scheme, nt, frequency, {points(sources), points(receivers), mode}, save_wavefield}, path);
        }), py::kw_only(), py::arg("shape"), py::arg("extent"), py::arg("dt"), py::arg("nt"),
            py::arg("space_order"), py::arg("frequency"), py::arg("sources"), py::arg("receivers"),
            py::arg("shot_mode") = "simultaneous", py::arg("boundary") = "none",
            py::arg("sponge_width") = 0, py::arg("sponge_strength") = 0., py::arg("save_wavefield") = false,
            py::arg("execution") = "native")
        .def("propagate", &Binding::propagate, py::arg("velocity").noconvert(),
             "Borrow an aligned C-order field. Return traces, final field and snapshots.")
        .def_property_readonly("last_run_ns", [](const Binding& b) { return b.last_run_ns.load(); },
                               "Time in the last native run, excluding Python array wrapping.");
}

}  // namespace

PYBIND11_MODULE(wavesleuth_native, module) {
    module.doc() = "WaveSleuth native operations";
    module.attr("backend") = "native";
    py::list backends;
    backends.append("native");
    backends.append("optimized");
#ifdef _OPENMP
    backends.append("openmp");
#endif
    if (wavesleuth::cuda_compiled()) {
        backends.append("cuda-baseline");
        backends.append("cuda");
    }
    module.attr("forward_backends") = py::tuple(backends);
    module.def("cuda_status", [] {
        const auto info = wavesleuth::cuda_status();
        py::dict result;
        result["available"] = info.available;
        result["description"] = info.description;
        return result;
    }, "Probe the current CUDA device on demand.");
    module.def("squared_slowness", &material, py::arg("velocity").noconvert(),
               "Return a new squared slowness field from a borrowed float32 (nx, nz) array.");
    bind_solver<float>(module, "Forward32");
    bind_solver<double>(module, "Forward64");
}
