// Cache, budget and scheduling controls independent of the Python binding.
#include <wavesleuth/batch.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace {
using namespace wavesleuth;

void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

template<class F> void rejects(F call) {
    try { call(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("Invalid workload accepted");
}

template<class T>
void exercise(Strategy strategy, Boundary boundary, int order) {
    const auto execution = strategy == Strategy::serial ? Execution::optimized :
        strategy == Strategy::batched ? Execution::cuda : Execution::openmp;
    const Scheme scheme{{{17, 23}, 1, 1.375}, .01, order, boundary, 4, 6};
    const Acquisition acq{{{0, 0}, {.4, .7}, {.4, .7}}, {{0, 0}, {.36, .68}, {1, 1.375}},
                          order == 2 ? ShotMode::simultaneous : ShotMode::sequential};
    const ForwardConfig cfg{scheme, 46, 10, acq};
    std::vector<T> model(17*23, T{1.5});
    for (int i = 0; i < 17; ++i)
        for (int j = 0; j < 23; ++j)
            if ((i-8)*(i-8) + (j-11)*(j-11) <= 16) model[i*23+j] = 2;
    ForwardResult<T> observation;
    ForwardSolver<T>(cfg).run(model, observation);
    const auto& traces = observation.traces;
    SearchOptions plan;
    plan.strategy = strategy;
    plan.threads = 4;
    plan.batch_size = 2;
    plan.max_candidates = 6;
    ForwardSolver<T> base(cfg, execution);
    auto make = [&](SearchOptions options) {
        return CircleBatch<T>(base, traces, {}, T{1.5}, options);
    };
    const std::array<Circle, 4> circles{{
        {.5, .6875, .25, 2.}, {.3, .55, .1, 1.9},
        {.500000001, .6875, .25, 2.}, {.4, .3, .2, 1.7}
    }};
    auto session = make(plan);
    const std::array<std::size_t, 3> pick{3, 2, 0};
    const auto first = session.evaluate(circles, Metric::l2, pick);
    const auto& stats = first.stats;
    check(stats.capacity == 2 && stats.unique == 3 && stats.batches == 2 &&
          stats.cache_hits == 1 && stats.simulations == 3*base.gathers(), "Accounting or tail error");
    check(first.ranking[0] == 0 && first.ranking[1] == 2 && first.l2[0] == first.l2[2],
          "Stable ranking failed");
    check(first.l2[0] < (sizeof(T) == 4 ? 1.e-9 : 1.e-23), "Wrong recovered model");
    check(first.traces.size() == 3*traces.size(), "Trace shape error");
    for (std::size_t i = 0; i < traces.size(); ++i) {
        check(first.traces[traces.size()+i] == first.traces[2*traces.size()+i], "Duplicate trace changed");
        check(std::abs(first.traces[traces.size()+i] - traces[i]) <
              256*std::numeric_limits<T>::epsilon(), "Extracted trace discrepancy");
    }
    if (strategy == Strategy::batched) {
        check(stats.h2d == 3*4*sizeof(T) &&
              stats.d2h == 3*2*sizeof(double) + 2*sizeof(int) + first.traces.size()*sizeof(T),
              "Unexpected CUDA transfer");
    } else check(!stats.h2d && !stats.d2h && !stats.setup_h2d, "CPU transfer reported");
    rejects([&] { session.evaluate(circles, Metric::l2, std::array<std::size_t, 1>{0}); });
    auto moved = std::move(session);
    auto replay = moved.evaluate(circles, Metric::correlation);
    check(replay.stats.requested == 4 && replay.stats.evaluated == 2 && !replay.stats.unique &&
          !replay.stats.simulations && !replay.stats.h2d && !replay.stats.d2h &&
          replay.mismatch[0] == first.correlation[0], "Failed cached metric or cumulative budget");
    check(moved.evaluate(circles, Metric::l2).ranking.empty(), "Budget overrun");

    // A limit one byte below two slots forces three launches of one model.
    plan.memory_bytes = stats.workspace_bytes - 1;
    auto smaller = make(plan);
    auto invalid = circles;
    invalid[3].velocity = 100;
    rejects([&] { smaller.evaluate(invalid, Metric::l2); });
    auto second = smaller.evaluate(circles, Metric::l2);
    check(second.stats.capacity == 1 && second.stats.batches == 3 &&
          second.mismatch == first.mismatch, "Memory cap or failed-call recovery");
    plan.memory_bytes = second.stats.workspace_bytes-1;
    rejects([&] { make(plan); });
}

template<class T>
void run(Strategy strategy) {
    for (auto boundary : {Boundary::sponge, Boundary::dirichlet, Boundary::zero_exterior})
        for (int order : {2, 4}) exercise<T>(strategy, boundary, order);
}
}  // namespace

int main(int argc, char**) {
    try {
        if (argc == 2) {
            if (!cuda_available()) return 77;
            run<float>(Strategy::batched);
            run<double>(Strategy::batched);
        } else {
            run<float>(Strategy::serial);
            run<double>(Strategy::serial);
#ifdef _OPENMP
            for (auto mode : {Strategy::candidates, Strategy::shots, Strategy::spatial, Strategy::hybrid}) {
                run<float>(mode);
                run<double>(mode);
            }
#endif
        }
        std::cout << "Circle populations passed in both precisions, both orders and all boundaries\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
