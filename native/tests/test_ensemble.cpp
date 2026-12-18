#include <wavesleuth/mpi/ensemble.hpp>

#include <iostream>
#include <random>

namespace mpi = wavesleuth::mpi;

namespace {
void expect(bool condition) {
    if (!condition) throw std::runtime_error("Unexpected ensemble result");
}

void trials(MPI_Comm comm) {
    const int id = mpi::rank(comm), n = mpi::size(comm);
    const auto draw = [](std::uint64_t seed) { return double(std::mt19937(unsigned(seed))()); };
    for (std::size_t count : {0, 2, 23}) {
        for (auto policy : {mpi::Schedule::block, mpi::Schedule::cyclic}) {
            const auto part = mpi::block(count, id, n);
            std::size_t calls = 0;
            auto sample = mpi::ensemble(comm, 777, count, 2, policy,
                [&](auto i, std::span<double> row) {
                    const auto expected = policy == mpi::Schedule::block ? part.first+calls : calls*n+id;
                    expect(i == 777+expected);
                    row[0] = i;
                    row[1] = draw(i);
                    ++calls;
                });
            expect(calls == part.count && sample.local_trials == calls);
            expect(sample.rows.size() == (id == 0 ? count*2 : 0));
            if (!id)
                for (std::size_t i = 0; i < count; ++i)
                    expect(sample.rows[2*i] == 777+i && sample.rows[2*i+1] == draw(777+i));
        }
    }
}

void failures(MPI_Comm comm) {
    auto bad = [&](std::uint64_t first, std::size_t count, std::size_t width, mpi::Trial f) {
        try {
            mpi::ensemble(comm, first, count, width, mpi::Schedule::block, f);
        } catch (const std::exception&) { return; }
        throw std::runtime_error("Missing collective failure");
    };
    const auto skip = [](auto, auto) {};
    bad(UINT64_MAX, 2, 1, skip);
    bad(1, 1, 0, skip);
    bad(0, SIZE_MAX, 2, skip);
    bad(0, 2, 1, skip);  // unfilled rows
    if (mpi::size(comm) > 1) bad(mpi::rank(comm), 0, 1, skip);
    bad(4, 13, 1, [](auto i, auto row) {
        if (i == 16) throw std::runtime_error("last trial failed");
        row[0] = i;
    });
    trials(comm);
}
}  // namespace

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    try {
        expect(provided >= MPI_THREAD_FUNNELED);
        failures(MPI_COMM_WORLD);
        MPI_Comm group;
        const auto id = mpi::rank(MPI_COMM_WORLD);
        mpi::check(MPI_Comm_split(MPI_COMM_WORLD, id%2, -id, &group));
        failures(group);
        mpi::check(MPI_Comm_free(&group));
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    MPI_Finalize();
}
