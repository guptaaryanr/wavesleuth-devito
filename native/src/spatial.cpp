#include <wavesleuth/mpi/spatial.hpp>
#include "stencil.hpp"
#include "survey.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

namespace wavesleuth::mpi {
namespace {
using std::size_t;
namespace survey = wavesleuth::detail::survey;

template<class T>
MPI_Datatype scalar() {
    return std::is_same_v<T, float> ? MPI_FLOAT : MPI_DOUBLE;
}

Block extend(Block rows, size_t radius, size_t nx) {
    if (!rows.count) return {};
    const auto left = std::min(rows.first, radius);
    const auto right = std::min(nx - rows.first - rows.count, radius);
    return {rows.first - left, left + rows.count + right};
}
}  // namespace

template<class T>
SpatialSolver<T>::SpatialSolver(MPI_Comm parent, const ForwardConfig& config, int threads)
    : comm_(parent), scheme_(config.scheme), threads_(threads),
      gathers_(config.acquisition.mode == ShotMode::sequential ? config.acquisition.sources.size() : 1),
      receivers_(config.acquisition.receivers.size()), save_(config.save_wavefield) {
    const auto comm = comm_.get();
    require_survey(comm, config);
    const auto me = rank(comm), ranks = size(comm);
    const auto [nx, nz] = scheme_.grid.shape;
    bool valid = true;
    try {
        const auto scales = survey::grid_scales<T>(scheme_);
        ix2_ = scales.inv_dx2;
        iz2_ = scales.inv_dz2;
        dt2_ = scales.dt2;
        const int radius = scheme_.space_order / 2;
        const size_t limit = std::numeric_limits<int>::max();
        const auto samples = survey::product(survey::product(gathers_, config.nt), receivers_);
        survey::require(samples <= limit && nz <= limit / radius, "MPI message too large");
        pulse_ = survey::pulse<T>(config, gathers_);
        survey::require(threads_ >= 1, "Invalid thread count");
#ifndef _OPENMP
        survey::require(threads_ == 1, "Rebuild with OpenMP for multiple threads");
#endif
        int provided;
        check(MPI_Query_thread(&provided));
        survey::require(threads_ == 1 || provided >= MPI_THREAD_FUNNELED, "Need MPI_THREAD_FUNNELED");

        owned_ = block(nx, me, ranks);
        padded_ = extend(owned_, radius, nx);
        const auto cells = padded_.count * nz;
        previous_.resize(cells);
        current_.resize(cells);
        mass_.resize(cells);
        damping_ = survey::damping_rows<T>(scheme_, padded_.first, padded_.count);
        partial_.resize(samples);

        // Send owned rows directly to every slab that needs them, even
        // across a one-row partition for the fourth-order stencil.
        auto owner = [&](int peer) {
            return peer >= 0 && peer < ranks ? block(nx, peer, ranks) : Block{};
        };
        auto transfer = [&](Block from, Block to, int peer) {
            const auto begin = std::max(from.first, to.first);
            const auto end = std::min(from.first + from.count, to.first + to.count);
            if (end <= begin) return Transfer{};
            return Transfer{peer, int((end - begin) * nz), (begin - padded_.first) * nz};
        };
        for (int d = -radius; d <= radius; ++d) {
            if (!d) continue;
            const auto send = transfer(owned_, extend(owner(me + d), radius, nx), me + d);
            const auto receive = transfer(owner(me - d), padded_, me - d);
            if (send.count || receive.count) channels_.push_back({send, receive});
        }

        // A point may straddle a cut. Retain only contributions from owned
        // nodes, in the original point and corner order. Walls always vanish.
        auto locate = [&](const std::vector<Point>& points, std::vector<Corner>& out) {
            for (size_t p = 0; p < points.size(); ++p) {
                const auto s = survey::stencil<T>(scheme_.grid, points[p]);
                for (size_t j = 0; j < 4; ++j) {
                    const auto i = s.indices[j], x = i / nz, z = i % nz;
                    if (x < owned_.first || x >= owned_.first + owned_.count) continue;
                    if (scheme_.boundary == Boundary::dirichlet &&
                        (x == 0 || x + 1 == nx || z == 0 || z + 1 == nz)) continue;
                    out.push_back({p, i - padded_.first * nz, s.weights[j]});
                }
            }
        };
        locate(config.acquisition.sources, sources_);
        locate(config.acquisition.receivers, sensors_);
    } catch (const std::exception&) {
        valid = false;
    }
    require_all(comm, valid, "Invalid spatial survey, thread support or local workspace");
}

template<class T>
SpatialStats SpatialSolver<T>::run(std::span<const T> velocity, ForwardResult<T>& output, Exchange mode) {
    SpatialStats stats;
    const auto started = MPI_Wtime();
    const auto comm = comm_.get();
    const auto nz = scheme_.grid.shape.nz;
    const auto local = nz * owned_.count;
    bool valid = velocity.size() == local;
    try {
        if (local) {
            const auto offset = (owned_.first - padded_.first) * nz;
            survey::stage_mass<T>(scheme_, {ix2_, iz2_, dt2_}, velocity,
                                  std::span(damping_).subspan(offset, local),
                                  std::span(mass_).subspan(offset, local));
        }
        const size_t stride = std::max<size_t>(1, pulse_.size() / 12);
        const auto frames = save_ ? 1 + (pulse_.size() - 1) / stride : 0;
        output.final_wavefield.resize(save_ ? local : 0);
        output.snapshots.assign(survey::product(frames, local), T{});
        output.traces.resize(rank(comm) == 0 ? partial_.size() : 0);
    } catch (const std::exception&) {
        valid = false;
    }
    std::fill(partial_.begin(), partial_.end(), T{});
    const auto prepared = MPI_Wtime();
    const std::array<int, 2> protocol{int(mode), int(sizeof(T))};
    auto expected = protocol;
    check(MPI_Bcast(expected.data(), 2, MPI_INT, 0, comm));
    require_all(comm, valid && expected == protocol && (mode == Exchange::blocking || mode == Exchange::overlap),
                "Invalid spatial velocity, CFL, output buffer or inconsistent halo exchange protocol");
    stats.collective_seconds = MPI_Wtime() - prepared;

    if (local) {
        valid = scheme_.space_order == 2 ? advance<2>(output, mode, stats) : advance<4>(output, mode, stats);
    }

    // Complete the same message schedule even on numerical failure. Check
    // all fields and the reduced samples before exposing a successful run.
    const auto finished = MPI_Wtime();
    check(MPI_Reduce(partial_.data(), output.traces.data(), int(partial_.size()),
                     scalar<T>(), MPI_SUM, 0, comm));
    valid &= std::all_of(output.traces.begin(), output.traces.end(), [](T v) { return std::isfinite(v); });
    require_all(comm, valid, "Nonfinite distributed wavefield or trace");
    const auto ended = MPI_Wtime();
    stats.collective_seconds += ended - finished;
    stats.compute_seconds = ended - started - stats.halo_seconds - stats.collective_seconds;
    for (const auto& channel : channels_)
        stats.halo_bytes += sizeof(T) * channel.send.count * (pulse_.size() - 2) * gathers_;
    stats.workspace_bytes = sizeof(T) * (4 * mass_.size() + pulse_.size() + partial_.size())
                          + sizeof(Corner) * (sources_.size() + sensors_.size());
    return stats;
}

template<class T>
template<int Order>
bool SpatialSolver<T>::advance(ForwardResult<T>& output, Exchange mode, SpatialStats& stats) {
    const auto comm = comm_.get();
    const auto [nx, nz] = scheme_.grid.shape;
    const bool wall = scheme_.boundary == Boundary::dirichlet;
    const auto offset = owned_.first - padded_.first;
    const auto first = offset + (wall && owned_.first == 0);
    const auto last = offset + owned_.count - (wall && owned_.first + owned_.count == nx);
    constexpr size_t radius = Order / 2;
    // Only trim where incoming halos are present. On very thin slabs
    // the two edge bands can meet or overlap. Update each row once.
    const auto begin = std::min(last, first + (owned_.first > 0 ? radius : 0));
    const auto end = owned_.first + owned_.count == nx ? last : last - std::min(last - begin, radius);
    const auto nt = pulse_.size();
    const size_t stride = std::max<size_t>(1, nt / 12);
    const detail::Update<T> update{padded_.count, nz, mass_.data(), damping_.data(),
                                   ix2_, iz2_, dt2_, static_cast<T>(scheme_.dt), wall};
    T* current = current_.data();
    T* previous = previous_.data();
    auto rows = [&](size_t lo, size_t hi) {
        int failed = 0;
#ifdef _OPENMP
        if (threads_ > 1) {
            #pragma omp parallel for num_threads(threads_) schedule(static) reduction(|:failed)
            for (size_t x = lo; x < hi; ++x)
                failed |= update.template row<Order>(x, current, previous);
            return failed;
        }
#endif
        for (size_t x = lo; x < hi; ++x)
            failed |= update.template row<Order>(x, current, previous);
        return failed;
    };

    int bad = 0;
    auto source = sources_.begin();
    for (size_t shot = 0; shot < gathers_; ++shot) {
        std::fill(current_.begin(), current_.end(), T{});
        std::fill(previous_.begin(), previous_.end(), T{});
        const auto stop = gathers_ == 1 ? sources_.end()
            : std::find_if(source, sources_.end(), [shot](const Corner& c) { return c.point != shot; });
        for (size_t n = 1; n < nt - 1; ++n) {
            if (channels_.empty()) {
                bad |= rows(first, last);
            } else if (mode == Exchange::blocking) {
                const auto t = MPI_Wtime();
                for (const auto& [s, r] : channels_)
                    check(MPI_Sendrecv(current + s.offset, s.count, scalar<T>(), s.peer, 0,
                                       current + r.offset, r.count, scalar<T>(), r.peer, 0,
                                       comm, MPI_STATUS_IGNORE));
                stats.halo_seconds += MPI_Wtime() - t;
                bad |= rows(first, last);
            } else {
                // At most two peers on each side. Sends only read current.
                // All writes go to the old plane until requests complete.
                std::array<MPI_Request, 4 * radius> requests;
                int k = 0;
                const auto post = MPI_Wtime();
                for (const auto& [s, r] : channels_)
                    if (r.count) check(MPI_Irecv(current + r.offset, r.count, scalar<T>(), r.peer, 0,
                                                 comm, &requests[k++]));
                for (const auto& [s, r] : channels_)
                    if (s.count) check(MPI_Isend(current + s.offset, s.count, scalar<T>(), s.peer, 0,
                                                 comm, &requests[k++]));
                stats.halo_seconds += MPI_Wtime() - post;
                bad |= rows(begin, end);
                const auto wait = MPI_Wtime();
                check(MPI_Waitall(k, requests.data(), MPI_STATUSES_IGNORE));
                stats.halo_seconds += MPI_Wtime() - wait;
                for (auto x = first; x < begin; ++x) bad |= update.template row<Order>(x, current, previous);
                for (auto x = end; x < last; ++x) bad |= update.template row<Order>(x, current, previous);
            }
            const T signal = dt2_ * pulse_[n];
            for (auto it = source; it != stop; ++it) {
                previous[it->index] += signal * it->weight / mass_[it->index];
                bad |= !std::isfinite(previous[it->index]);
            }
            for (const auto& c : sensors_)
                partial_[(shot * nt + n) * receivers_ + c.point] += c.weight * previous[c.index];

            std::swap(previous, current);
            if (save_ && shot + 1 == gathers_) {
                const auto count = owned_.count * nz;
                if ((n + 1) % stride == 0)
                    std::copy_n(current + offset * nz, count, output.snapshots.data() + (n + 1) / stride * count);
                if (n + 2 == nt)
                    std::copy_n(current + offset * nz, count, output.final_wavefield.data());
            }
        }
        source = stop;
    }
    return bad == 0;
}

template class SpatialSolver<float>;
template class SpatialSolver<double>;

}  // namespace wavesleuth::mpi
