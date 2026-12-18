#pragma once

#include <wavesleuth/acoustic.hpp>
#include <wavesleuth/mpi/common.hpp>

namespace wavesleuth::mpi {

enum class Exchange { blocking, overlap };

struct SpatialStats {
    double halo_seconds{}, collective_seconds{}, compute_seconds{};
    std::size_t halo_bytes{}, workspace_bytes{};  // local sends, local numeric storage
};

// Collective lifetime within MPI's lifetime. Each rank owns contiguous x
// rows with z varying fastest. The grid and acquisition are global metadata.
template<class T>
class SpatialSolver {
public:
    SpatialSolver(MPI_Comm comm, const ForwardConfig& config, int threads = 1);
    [[nodiscard]] Block rows() const noexcept { return owned_; }

    // Input and saved fields contain owned cells only. Rank zero receives
    // traces. All ranks participate even when rows().count is zero.
    SpatialStats run(std::span<const T> local_velocity, ForwardResult<T>& output,
                     Exchange mode = Exchange::blocking);

private:
    struct Transfer {
        int peer{MPI_PROC_NULL}, count{};
        std::size_t offset{};
    };
    struct Channel {
        Transfer send, receive;
    };
    struct Corner {
        std::size_t point, index;
        T weight;
    };

    template<int Order>
    bool advance(ForwardResult<T>& output, Exchange mode, SpatialStats& stats);

    Communicator comm_;
    Scheme scheme_;
    Block owned_{}, padded_{};
    int threads_;
    std::size_t gathers_, receivers_;
    bool save_;
    T ix2_, iz2_, dt2_;
    std::vector<Channel> channels_;
    std::vector<Corner> sources_, sensors_;
    std::vector<T> pulse_, mass_, damping_, previous_, current_, partial_;
};

extern template class SpatialSolver<float>;
extern template class SpatialSolver<double>;

}  // namespace wavesleuth::mpi
