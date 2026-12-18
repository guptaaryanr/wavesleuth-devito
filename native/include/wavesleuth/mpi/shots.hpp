#pragma once

#include <wavesleuth/change.hpp>
#include <wavesleuth/mpi/common.hpp>

namespace wavesleuth::mpi {

// Per rank since construction or reset_stats(). A collective's logical
// payload counts one operand, independently of the MPI transport algorithm.
struct ShotStats {
    double collective_seconds{}, wave_seconds{};
    std::size_t payload_bytes{}, collectives{}, wave_workspace_bytes{};
    std::size_t recomputed_steps{}, forward_steps{}, reverse_steps{};
};

// Collective FP64 field operations on a sequential, trace-only survey.
// Every rank supplies the same full model, masks, prior and solve controls.
// Trace inputs/outputs, observation masks and nuisance bases are shot-local.
// Forward and reverse workspace policies may differ between ranks.
class Shots {
public:
    Shots(MPI_Comm parent, const ForwardConfig& config, Execution path = Execution::reference);

    [[nodiscard]] Block local_shots() const { return shots_; }
    [[nodiscard]] std::size_t local_samples() const { return samples_; }
    [[nodiscard]] const ShotStats& stats() const { return stats_; }
    void reset_stats() { stats_ = {}; }

    // Loss and model-space results are replicated. Wave counters are local.
    FieldResult<double> run(const FieldRequest<double>& request);
    std::vector<double> normal(const ChangeProblem<double>& problem, std::span<const double> direction);
    ChangeResult<double> solve(const ChangeProblem<double>& problem, std::span<const double> data,
                               CGOptions options, Preconditioner kind = Preconditioner::none);

private:
    Communicator team_;
    Grid2D grid_;
    Block shots_;
    std::size_t samples_{};
    std::unique_ptr<ForwardSolver<double>> solver_;
    ShotStats stats_;
};

}  // namespace wavesleuth::mpi
