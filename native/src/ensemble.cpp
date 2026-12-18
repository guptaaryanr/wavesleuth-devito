#include <wavesleuth/mpi/ensemble.hpp>

#include <array>
#include <climits>
#include <cmath>
#include <limits>

namespace wavesleuth::mpi {

EnsembleResult ensemble(MPI_Comm comm, std::uint64_t first, std::size_t count,
                        std::size_t columns, Schedule schedule, const Trial& trial) {
    int inter;
    check(MPI_Comm_test_inter(comm, &inter));
    if (inter) throw std::invalid_argument("Expected an MPI intracommunicator");
    const auto start = MPI_Wtime();
    const int id = rank(comm), n = size(comm);
    const bool cyclic = schedule == Schedule::cyclic;
    const std::array<std::uint64_t, 4> args{first, count, columns, std::uint64_t(schedule)};
    auto reference = args;
    check(MPI_Bcast(reference.data(), 4, MPI_UINT64_T, 0, comm));
    require_all(comm, reference == args && columns && columns <= INT_MAX && count <= INT_MAX/columns &&
                (count == 0 || count-1 <= UINT64_MAX-first) && (cyclic || schedule == Schedule::block)
                && trial, "Invalid or inconsistent ensemble dimensions, schedule or callback");
    const double validation = MPI_Wtime()-start;

    const auto mine = block(count, id, n);
    const auto offset = [&](int owner, std::size_t row, Block b) {
        return cyclic ? owner + row*n : b.first + row;
    };

    EnsembleResult result;
    result.local_trials = mine.count;
    std::vector<double> local, packed;
    std::vector<int> sizes, displacements;
    bool allocated = true;
    try {
        local.resize(columns*mine.count, std::numeric_limits<double>::quiet_NaN());
        if (id == 0) {
            sizes.resize(n);
            displacements.resize(n);
            result.rows.resize(count*columns);
            if (cyclic) packed.resize(count*columns);
            for (int p = 0; p < n; ++p) {
                const auto part = block(count, p, n);
                sizes[p] = int(columns*part.count);
                displacements[p] = int(columns*part.first);
            }
        }
    } catch (...) { allocated = false; }
    const auto ready = MPI_Wtime();
    require_all(comm, allocated, "Insufficient memory for ensemble batch");

    const auto before = MPI_Wtime();
    std::size_t failure = count;
    for (std::size_t i = 0; i < mine.count; ++i) {
        const auto index = offset(id, i, mine);
        const auto row = std::span(local).subspan(i*columns, columns);
        try {
            trial(first+index, row);
            if (std::all_of(row.begin(), row.end(), [](double x) { return std::isfinite(x); }))
                continue;
        } catch (...) {
            // No rank can leave before failures have been agreed.
        }
        failure = index;
        break;
    }
    const auto after = MPI_Wtime();
    result.work_seconds = after-before;
    int local_error = int(failure), failed;
    check(MPI_Allreduce(&local_error, &failed, 1, MPI_INT, MPI_MIN, comm));
    if (failed < int(count))
        throw std::runtime_error("Failed or non-finite ensemble trial " + std::to_string(first+failed));

    check(MPI_Gatherv(local.data(), int(local.size()), MPI_DOUBLE,
                      cyclic ? packed.data() : result.rows.data(), sizes.data(), displacements.data(),
                      MPI_DOUBLE, 0, comm));
    result.collective_seconds = validation + (before-ready) + (MPI_Wtime()-after);
    if (cyclic && id == 0) {
        for (int p = 0; p < n; ++p) {
            const auto part = block(count, p, n);
            for (std::size_t i = 0; i < part.count; ++i)
                std::copy_n(packed.data()+columns*(part.first+i), columns,
                            result.rows.data()+columns*offset(p, i, part));
        }
    }
    return result;
}

}  // namespace wavesleuth::mpi
