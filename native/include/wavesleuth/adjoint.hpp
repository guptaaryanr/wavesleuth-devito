#pragma once

#include <wavesleuth/acoustic.hpp>
#include <cstdint>

namespace wavesleuth {

enum class FieldAction { predict, jvp, vjp, loss_gradient };
enum class Storage { full, selective, checkpoint, recompute };

struct ReverseOptions {
    Storage storage{Storage::full};
    std::size_t interval{};       // 0 chooses the smallest checkpoint workspace
    std::size_t memory_bytes{};   // 0 leaves the numerical workspace uncapped
    int threads{1};
    std::span<const std::uint8_t> active{};  // empty means all cells
};

template<class T>
struct FieldRequest {
    FieldAction action;
    std::span<const T> mass;       // squared slowness, (x,z)
    std::span<const T> input{};    // direction, trace seed or observations
    std::span<const T> weights{};  // optional diagonal W, same layout as observations
    ReverseOptions options{};
};

struct FieldStats {
    std::size_t forward_steps{}, reverse_steps{}, recomputed_steps{};
    std::size_t history_bytes{}, workspace_bytes{}, interval{};
    int workers{1};
};

template<class T>
struct FieldResult {
    std::vector<T> traces;    // F(m) or Jv, (gather,time,receiver), empty for vjp
    std::vector<T> gradient;  // J^T w or gradient of the weighted loss
    std::vector<T> residual;  // unweighted predicted minus observed
    double loss{};
    FieldStats stats;
};

// Borrow all inputs for this call. Use a trace-only solver, one caller at
// a time. The solver's velocity API and stored source geometry stay intact.
template<class T>
class FieldOperator {
public:
    static FieldResult<T> run(ForwardSolver<T>& solver, const FieldRequest<T>& request);
    // Validate a model and reverse settings without running a shot. Workspace
    // limits are checked on actual wave calls, including device allocations.
    static void check_reverse(const ForwardSolver<T>& solver, std::span<const T> mass,
                              const ReverseOptions& options);
};

extern template class FieldOperator<float>;
extern template class FieldOperator<double>;

}  // namespace wavesleuth
