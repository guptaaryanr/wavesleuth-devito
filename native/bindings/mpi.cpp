#include <wavesleuth/mpi/ensemble.hpp>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

namespace py = pybind11;
namespace mpi = wavesleuth::mpi;

namespace {
MPI_Comm world = MPI_COMM_NULL;

void main_thread() {
    int ended;
    MPI_Finalized(&ended);
    if (ended) throw std::runtime_error("MPI has already been finalized");
    int main;
    mpi::check(MPI_Is_thread_main(&main));
    if (!main) throw std::runtime_error("Call MPI from the thread that initialized it");
}

py::object run(py::object count, py::object width, py::object callback,
               py::object schedule, py::object first) {
    main_thread();
    std::size_t n = 0, columns = 0;
    std::uint64_t begin = 0;
    mpi::Schedule policy = mpi::Schedule::cyclic;
    bool valid = PyCallable_Check(callback.ptr());
    try {
        n = count.cast<std::size_t>();
        columns = width.cast<std::size_t>();
        begin = first.cast<std::uint64_t>();
        const auto name = schedule.cast<std::string>();
        if (name == "block") policy = mpi::Schedule::block;
        else if (name != "cyclic") valid = false;
    } catch (const std::exception&) { valid = false; }
    mpi::require_all(world, valid, "Expected nonnegative counts, block or cyclic and a trial function");

    auto result = mpi::ensemble(world, begin, n, columns, policy,
        [&](std::uint64_t index, std::span<double> row) {
            using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;
            const auto values = Array::ensure(callback(index));
            if (!values || values.ndim() != 1 || std::size_t(values.size()) != columns)
                throw std::invalid_argument("Trial result must contain the requested number of columns");
            std::copy_n(values.data(), columns, row.data());
        });

    py::object output = py::none();
    bool ready = true;
    if (mpi::rank(world) == 0) {
        try {
            py::array_t<double> data({py::ssize_t(n), py::ssize_t(columns)});
            std::copy(result.rows.begin(), result.rows.end(), data.mutable_data());
            output = std::move(data);
        } catch (...) { ready = false; }
    }
    mpi::require_all(world, ready, "Failed to construct root ensemble result");
    return output;
}
}  // namespace

PYBIND11_MODULE(wavesleuth_mpi, module) {
    auto threading = py::module_::import("threading");
    if (!threading.attr("current_thread")().is(threading.attr("main_thread")()))
        throw std::runtime_error("Import wavesleuth_mpi on the main Python thread");
    int active, done, level;
    MPI_Initialized(&active);
    MPI_Finalized(&done);
    if (done) throw std::runtime_error("MPI has already been finalized");
    if (active) mpi::check(MPI_Query_thread(&level));
    else mpi::check(MPI_Init_thread(nullptr, nullptr, MPI_THREAD_FUNNELED, &level));
    if (level < MPI_THREAD_FUNNELED) {
        if (!active) MPI_Finalize();
        throw std::runtime_error("MPI_THREAD_FUNNELED required");
    }
    main_thread();
    mpi::check(MPI_Comm_dup(MPI_COMM_WORLD, &world));
    mpi::check(MPI_Comm_set_errhandler(world, MPI_ERRORS_RETURN));
    py::module_::import("atexit").attr("register")(py::cpp_function([active]() {
        int ended;
        MPI_Finalized(&ended);
        if (!ended) {
            MPI_Comm_free(&world);
            if (!active) MPI_Finalize();
        }
    }));
    module.doc() = "Collective experiment batches on a private copy of MPI_COMM_WORLD.";
    module.attr("rank") = mpi::rank(world);
    module.attr("size") = mpi::size(world);
    module.def("barrier", [] { main_thread(); mpi::check(MPI_Barrier(world)); });
    module.def("agree", [](const py::object& ok) {
        main_thread();
        mpi::require_all(world, ok.is(py::bool_(true)), "At least one rank rejected the experiment");
    });
    module.def("broadcast", [](const py::object& flag) {
        main_thread();
        int value = PyBool_Check(flag.ptr()) ? int(flag.is(py::bool_(true))) : -1;
        mpi::check(MPI_Bcast(&value, 1, MPI_INT, 0, world));
        if (value < 0) throw std::invalid_argument("Expected a Boolean root decision");
        return value != 0;
    });
    module.def("run", &run, py::arg("n"), py::arg("columns"), py::arg("callback"), py::kw_only(),
               py::arg("schedule")="cyclic", py::arg("first")=0,
               "Run indexed trials. Only rank zero receives the ordered matrix of finite rows.");
}
