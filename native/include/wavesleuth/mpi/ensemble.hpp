#pragma once

#include <wavesleuth/mpi/common.hpp>
#include <cstdint>
#include <functional>

namespace wavesleuth::mpi {

enum class Schedule { block, cyclic };
using Trial = std::function<void(std::uint64_t index, std::span<double> output)>;

struct EnsembleResult {
    std::vector<double> rows;  // global trial order on rank zero only
    std::size_t local_trials{};
    double work_seconds{}, collective_seconds{};
};

// A batch must fit a single MPI_Gatherv. For large studies stream batches
// with increasing first, reusing one communicator and per-rank workspace.
// A trial fills all columns with finite numbers without calling MPI.
EnsembleResult ensemble(MPI_Comm comm, std::uint64_t first, std::size_t count,
                        std::size_t columns, Schedule schedule, const Trial& trial);

}  // namespace wavesleuth::mpi
