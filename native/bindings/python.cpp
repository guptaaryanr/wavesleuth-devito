#include <wavesleuth/acoustic.hpp>
#include <wavesleuth/batch.hpp>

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

Strategy strategy(const std::string& name) {
    if (name == "serial") return Strategy::serial;
    if (name == "candidates") return Strategy::candidates;
    if (name == "shots") return Strategy::shots;
    if (name == "spatial") return Strategy::spatial;
    if (name == "hybrid") return Strategy::hybrid;
    if (name == "batched") return Strategy::batched;
    throw py::value_error("Invalid workload strategy");
}

Metric objective(const std::string& name) {
    if (name == "l2") return Metric::l2;
    if (name == "correlation") return Metric::correlation;
    throw py::value_error("Invalid objective metric");
}

py::dict statistics(const BatchStats& s) {
    using namespace py::literals;
    return py::dict("requested"_a=s.requested, "evaluated"_a=s.evaluated, "unique"_a=s.unique,
                    "cache_hits"_a=s.cache_hits, "simulations"_a=s.simulations, "batches"_a=s.batches,
                    "capacity"_a=s.capacity, "workspace_bytes"_a=s.workspace_bytes, "workers"_a=s.workers,
                    "setup_h2d"_a=s.setup_h2d, "h2d"_a=s.h2d, "d2h"_a=s.d2h,
                    "model_ms"_a=s.model_ms, "propagation_ms"_a=s.propagation_ms,
                    "objective_ms"_a=s.objective_ms, "transfer_ms"_a=s.transfer_ms);
}

template<class T>
std::span<const T> trace_view(const py::array& a, const ForwardSolver<T>& solver) {
    if (!a.dtype().equal(py::dtype::of<T>())) throw py::type_error("Trace dtype must match solver");
    if (a.ndim() != 3 || std::size_t(a.shape(0)) != solver.gathers() ||
        std::size_t(a.shape(1)) != solver.config().nt ||
        std::size_t(a.shape(2)) != solver.config().acquisition.receivers.size() ||
        !(a.flags() & py::array::c_style) || reinterpret_cast<std::uintptr_t>(a.data()) % alignof(T))
        throw py::value_error("Expected aligned C-order (gather,time,receiver) traces");
    return {static_cast<const T*>(a.data()), std::size_t(a.size())};
}

template<class T>
struct BoundBatch {
    CircleBatch<T> batch;
    std::mutex mutex;
    py::ssize_t ng, nt, nr;

    BoundBatch(const ForwardSolver<T>& solver, std::span<const T> obs, std::span<const T> bg,
               T speed, SearchOptions options)
        : batch(solver, obs, bg, speed, options), ng(solver.gathers()), nt(solver.config().nt),
          nr(solver.config().acquisition.receivers.size()) {}

    template<class Run>
    py::dict submit(Run run) {
        Population<T> r;
        {
            py::gil_scoped_release release;
            std::lock_guard lock(mutex);
            r = run();
        }
        py::dict result;
        const auto n = static_cast<py::ssize_t>(r.stats.evaluated);
        result["l2"] = take(std::move(r.l2), {n});
        result["correlation"] = take(std::move(r.correlation), {n});
        result["penalties"] = take(std::move(r.penalties), {n});
        result["mismatch"] = take(std::move(r.mismatch), {n});
        result["ranking"] = take(std::move(r.ranking), {n});
        const auto selected = static_cast<py::ssize_t>(r.traces.size()) / ng / nt / nr;
        result["traces"] = take(std::move(r.traces), {selected, ng, nt, nr});
        result["stats"] = statistics(r.stats);
        return result;
    }
};

template<class T>
void bind_batch(py::module_& module, py::class_<BoundSolver<T>>& forward) {
    using Batch = BoundBatch<T>;
    using Axis = std::vector<double>;
    py::class_<Batch>(module, sizeof(T) == 4 ? "CircleBatch32" : "CircleBatch64")
        .def("evaluate", [](Batch& self, const py::array& a, const std::string& name,
                            const std::vector<std::size_t>& extract) {
            if (!a.dtype().equal(py::dtype::of<double>())) throw py::type_error("Expected float64 parameters");
            if (a.ndim() != 2 || a.shape(1) != 4 || !(a.flags() & py::array::c_style) ||
                reinterpret_cast<std::uintptr_t>(a.data()) % alignof(double))
                throw py::value_error("Expected C-order (n,4) parameters");
            const auto count = std::size_t(a.shape(0));
            const auto* p = static_cast<const double*>(a.data());
            const auto metric = objective(name);
            return self.submit([&] {
                std::vector<Circle> circles(count);
                for (std::size_t i = 0; i < count; ++i)
                    circles[i] = {p[4*i], p[4*i+1], p[4*i+2], p[4*i+3]};
                return self.batch.evaluate(circles, metric, extract);
            });
        }, py::arg("candidates").noconvert(), py::arg("metric")="l2",
           py::arg("extract")=std::vector<std::size_t>{})
        .def("grid", [](Batch& self, const Axis& xs, const Axis& zs, const Axis& radii,
                        const Axis& speeds, const std::string& name) {
            const auto metric = objective(name);
            return self.submit([&] { return self.batch.grid(xs, zs, radii, speeds, metric); });
        }, py::arg("xs"), py::arg("zs"), py::arg("radii"), py::arg("velocities"), py::arg("metric")="l2");

    forward.def("circles", [](BoundSolver<T>& self, const py::array& observed, py::object background,
                              T speed, const std::string& method, std::size_t size,
                              std::size_t memory, int threads, std::size_t begin, std::size_t end,
                              bool normalize, std::size_t limit, double radius, double velocity,
                              double rw, double vw) {
        const auto obs = trace_view(observed, self.solver);
        std::span<const T> bg;
        if (!background.is_none()) {
            if (!py::isinstance<py::array>(background)) throw py::type_error("Expected a NumPy background");
            bg = trace_view(py::reinterpret_borrow<py::array>(background), self.solver);
        }
        SearchOptions opts{strategy(method), size, memory, threads, begin, end, normalize,
                           limit, radius, velocity, rw, vw};
        py::gil_scoped_release release;
        std::lock_guard lock(self.workspace);
        return std::make_unique<Batch>(self.solver, obs, bg, speed, opts);
    }, py::arg("observed").noconvert(), py::arg("background"), py::arg("background_velocity"),
       py::kw_only(), py::arg("strategy")="serial", py::arg("batch_size")=25,
       py::arg("memory_bytes")=256*1024*1024, py::arg("threads")=1, py::arg("begin")=0,
       py::arg("end")=SIZE_MAX, py::arg("normalize")=false, py::arg("max_candidates")=SIZE_MAX,
       py::arg("reference_radius")=1., py::arg("reference_velocity")=1.,
       py::arg("radius_weight")=0., py::arg("velocity_weight")=0.);
}

template<class Real>
void bind_solver(py::module_& module, const char* name) {
    using Binding = BoundSolver<Real>;
    py::class_<Binding> forward(module, name);
    bind_batch<Real>(module, forward);
    forward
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
