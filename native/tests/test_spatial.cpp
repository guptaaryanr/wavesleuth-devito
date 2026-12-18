#include <wavesleuth/mpi/spatial.hpp>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace wavesleuth;
using namespace wavesleuth::mpi;
using std::size_t;

template<class F>
void reject(MPI_Comm comm, F f) {
    bool rejected = false;
    try {
        f();
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require_all(comm, rejected, "Expected rejection on every rank");
}

ForwardConfig configuration(MPI_Comm comm, Shape2D shape, int order, Boundary boundary,
                            ShotMode mode, bool save = true) {
    const auto [nx, nz] = shape;
    const double lx = nx - 1, lz = (nz - 1) * .75;
    const Scheme scheme{{shape, lx, lz}, .125, order, boundary, 4, 3.};
    Acquisition points{{{0., 0.}, {lx, lz}, {1.25, 1.5}},
                       {{0., 0.}, {lx, lz}, {.125, .5}, {lx / 2, lz / 2}}, mode};
    for (int p = 1; p < size(comm); ++p) {
        const auto b = block(nx, p, size(comm));
        if (!b.count) continue;
        // Both injection and interpolation split across this partition.
        points.sources.push_back({b.first - .375, 1.375});
        points.receivers.push_back({b.first - .125, 1.125});
    }
    points.sources.push_back(points.sources.back());
    points.receivers.push_back(points.receivers.back());
    return {scheme, 43, 1.5, points, save};
}

template<class T>
bool close(std::span<const T> local, std::span<const T> expected) {
    if (expected.size() != local.size()) return false;
    double peak = 0., error = 0.;
    for (size_t i = 0; i < local.size(); ++i) {
        if (!std::isfinite(local[i]) || !std::isfinite(expected[i])) return false;
        peak = std::max(peak, std::abs(double(expected[i])));
        error = std::max(error, std::abs(double(expected[i]) - local[i]));
    }
    return error <= 16 * std::numeric_limits<T>::epsilon() * peak;
}

template<class T>
void compare(MPI_Comm comm, ForwardConfig config, int threads = 1) {
    const auto shape = config.scheme.grid.shape;
    const auto [nx, nz] = shape;
    const int ranks = size(comm), me = rank(comm);
    SpatialSolver<T> solver(comm, config, threads);
    const auto rows = solver.rows();
    const auto local = rows.count * nz, first = rows.first * nz;
    const auto expected_rows = block(nx, me, ranks);
    require_all(comm, rows.first == expected_rows.first && rows.count == expected_rows.count, "Wrong ownership");
    const size_t radius = config.scheme.space_order / 2;
    size_t sent = 0;
    for (size_t x = rows.first; x < rows.first + rows.count; ++x)
        for (int p = 0; p < ranks; ++p) {
            const auto b = block(nx, p, ranks);
            if (p != me && b.count && x + radius >= b.first && x < b.first + b.count + radius)
                ++sent;
        }
    ForwardSolver<T> reference(config);
    const auto expected_bytes = sent * nz * sizeof(T) * reference.gathers() * (config.nt - 2);
    ForwardResult<T> global, result, blocking;
    std::vector<T> speed(shape.size());
    for (size_t i = 0; i < speed.size(); ++i) speed[i] = T(1.2 + .7 * std::sin(.13 * i));
    reference.run(speed, global);
    const auto input = std::span<const T>(speed).subspan(first, local);
    for (const auto mode : {Exchange::blocking, Exchange::overlap}) {
        const auto stats = solver.run(input, result, mode);
        bool ok = stats.halo_bytes == expected_bytes && stats.workspace_bytes >= 4 * local * sizeof(T);
        ok &= me ? result.traces.empty() : close<T>(result.traces, global.traces);
        const auto frames = global.snapshots.size() / shape.size();
        if (config.save_wavefield) {
            ok &= close<T>(result.final_wavefield, std::span(global.final_wavefield).subspan(first, local));
            ok &= result.snapshots.size() == frames * local;
            for (size_t k = 0; ok && k < frames; ++k) {
                ok &= close<T>(std::span(result.snapshots).subspan(k * local, local),
                               std::span(global.snapshots).subspan(k * shape.size() + first, local));
            }
        } else {
            ok &= result.final_wavefield.empty() && result.snapshots.empty();
        }
        require_all(comm, ok, "Distributed pressure, trace, storage or communication count mismatch");
        if (mode == Exchange::blocking) blocking = result;
        else require_all(comm, blocking.traces == result.traces && blocking.snapshots == result.snapshots &&
                          blocking.final_wavefield == result.final_wavefield, "Overlap changed the solution");
    }
}

// A peak pulse at n = 1. Both the emitter and sensor have fractions
// (1/4, 3/4) on either side of a cut, with unequal material on the sides.
void impulse(MPI_Comm comm) {
    auto cfg = configuration(comm, {11, 8}, 4, Boundary::sponge, ShotMode::simultaneous);
    cfg.nt = 3;
    cfg.frequency = 12;
    const auto cut = size(comm) == 1 ? 5 : block(11, 1, size(comm)).first;
    cfg.acquisition.sources = cfg.acquisition.receivers = {{cut - .75, 2.75 * .75}};
    SpatialSolver<double> solver(comm, cfg);
    auto [start, count] = solver.rows();
    ForwardResult<double> result;
    result.final_wavefield.resize(count * 8);
    for (size_t x = 0; x < count; ++x)
        std::fill_n(result.final_wavefield.data() + x * 8, 8, x + start < cut ? 1. : 2.);
    solver.run(result.final_wavefield, result, Exchange::overlap);
    const double expected = (9 + 81 + 4 * (1 + 9)) / (256. * 64.);
    require_all(comm, rank(comm) || result.traces == std::vector<double>{0., expected, 0.},
                "Incorrect cross-partition impulse");
}

void invalid_inputs(MPI_Comm comm) {
    auto cfg = configuration(comm, {11, 9}, 4, Boundary::sponge, ShotMode::sequential);
    auto inconsistent = cfg;
    if (rank(comm) == 0) inconsistent.acquisition.receivers[0].x = size(comm) == 1 ? -1 : .1;
    reject(comm, [&] { SpatialSolver<float> bad(comm, inconsistent); });
    reject(comm, [&] { SpatialSolver<float> bad(comm, cfg, 0); });
    SpatialSolver<float> solver(comm, cfg);
    ForwardResult<float> result;
    std::vector<float> velocity(solver.rows().count * 9, 1.f);
    for (float bad : {std::numeric_limits<float>::quiet_NaN(), -1.f, 20.f}) {
        if (rank(comm) == 0) velocity.back() = bad;
        reject(comm, [&] { solver.run(velocity, result); });
    }
    if (rank(comm) == 0) velocity.pop_back();
    reject(comm, [&] { solver.run(velocity, result); });
    if (rank(comm) == 0) velocity.push_back(1.f);
    if (size(comm) > 1) reject(comm, [&] {
        solver.run(velocity, result, rank(comm) ? Exchange::overlap : Exchange::blocking);
    });
    if (size(comm) > 1) reject(comm, [&] {
        if (rank(comm)) {
            SpatialSolver<float> single(comm, cfg);
            single.run(velocity, result);
        } else {
            SpatialSolver<double> other(comm, cfg);
            ForwardResult<double> output;
            other.run(std::vector<double>(velocity.size(), 1.), output);
        }
    });
    solver.run(velocity, result);
    require_all(comm, rank(comm) || !result.traces.empty(), "Recovery failed");
}

// One rank overflows a point injection despite a stable CFL and valid
// input coefficients. Its neighbours must finish the exchange schedule.
void source_overflow(MPI_Comm comm) {
    const Scheme scheme{{{11, 9}, 5.e19, 4.e19}, 1.e15, 4};
    const Acquisition points{std::vector<Point>(100, {0., 0.}), {{5.e19, 4.e19}}};
    SpatialSolver<float> solver(comm, {scheme, 6, 1.5e-15, points});
    std::vector<float> velocity(solver.rows().count * 9, 2000.f);
    ForwardResult<float> result;
    reject(comm, [&] { solver.run(velocity, result, Exchange::overlap); });
    std::fill(velocity.begin(), velocity.end(), 1.f);
    solver.run(velocity, result);
}

void suite(MPI_Comm comm) {
    for (const auto boundary : {Boundary::dirichlet, Boundary::zero_exterior, Boundary::sponge}) {
        for (const auto order : {2, 4}) {
            for (const auto mode : {ShotMode::simultaneous, ShotMode::sequential}) {
                for (const auto shape : {Shape2D{5, 7}, Shape2D{17, 23}}) {
                    auto cfg = configuration(comm, shape, order, boundary, mode);
                    compare<float>(comm, cfg);
                    compare<double>(comm, cfg);
                }
            }
        }
    }
    auto wide = configuration(comm, {31, 3073}, 4, Boundary::sponge, ShotMode::simultaneous, false);
#ifdef _OPENMP
    compare<double>(comm, wide, 2);
#else
    compare<double>(comm, wide);
#endif
    impulse(comm);
    invalid_inputs(comm);
    source_overflow(comm);
}
}  // namespace

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    try {
        // Reorder to expose assumptions about MPI_COMM_WORLD rank or root.
        MPI_Comm comm;
        check(MPI_Comm_split(MPI_COMM_WORLD, 0, -rank(MPI_COMM_WORLD), &comm));
        suite(comm);
        if (rank(comm) == 0) std::cout << size(comm) << " ranks, blocking and overlap agree\n";
        check(MPI_Comm_free(&comm));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
}
