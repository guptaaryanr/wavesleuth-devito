#pragma once

#include <mpi.h>
#include <wavesleuth/acoustic.hpp>

#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>

namespace wavesleuth::mpi {

void require_survey(MPI_Comm comm, const ForwardConfig& config);

inline void check(int status) {
    if (status == MPI_SUCCESS) return;
    char text[MPI_MAX_ERROR_STRING];
    int length = 0;
    MPI_Error_string(status, text, &length);
    throw std::runtime_error(std::string(text, length));
}

inline int rank(MPI_Comm comm) {
    int value;
    check(MPI_Comm_rank(comm, &value));
    return value;
}

inline int size(MPI_Comm comm) {
    int value;
    check(MPI_Comm_size(comm, &value));
    return value;
}

// Every member calls, including ranks with no work. Application failures
// must be resolved before anyone enters the next data collective.
inline void require_all(MPI_Comm comm, bool local_ok, const char* message) {
    int valid = local_ok, all;
    check(MPI_Allreduce(&valid, &all, 1, MPI_INT, MPI_MIN, comm));
    if (!all) throw std::invalid_argument(message);
}

// Collective construction and destruction. The application owns MPI's lifetime.
class Communicator {
    MPI_Comm comm_ = MPI_COMM_NULL;
public:
    explicit Communicator(MPI_Comm parent) {
        int inter;
        check(MPI_Comm_test_inter(parent, &inter));
        if (inter) throw std::invalid_argument("Expected an MPI intracommunicator");
        check(MPI_Comm_dup(parent, &comm_));
        check(MPI_Comm_set_errhandler(comm_, MPI_ERRORS_RETURN));
    }
    ~Communicator() { MPI_Comm_free(&comm_); }
    Communicator(const Communicator&) = delete;
    Communicator& operator=(const Communicator&) = delete;
    [[nodiscard]] MPI_Comm get() const noexcept { return comm_; }
};

struct Block { std::size_t first, count; };

inline Block block(std::size_t n, int rank, int ranks) {
    if (rank < 0 || rank >= ranks) throw std::invalid_argument("Invalid partition");
    const std::size_t base = n/ranks, extra = n%ranks, i = rank;
    return {base*i + std::min(i, extra), base + (i < extra)};
}

}  // namespace wavesleuth::mpi
