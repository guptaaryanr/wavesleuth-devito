// Standalone MPI example linking against the installed wavesleuth::mpi target.
#include <wavesleuth/mpi/shots.hpp>
#include <cmath>
#include <iostream>

int main(int argc, char** argv) {
    using namespace wavesleuth;
    int level;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &level);
    try {
        if (level < MPI_THREAD_FUNNELED) throw std::runtime_error("Need MPI_THREAD_FUNNELED");
        ForwardConfig survey{
            {{{49, 41}, 48., 40.}, .1, 4, Boundary::sponge, 7, .3}, 261, .2,
            {{{9.,9.}, {9.,16.}, {9.,24.}, {9.,31.}}, {}, ShotMode::sequential}};
        for (int z = 8; z <= 32; z += 2) survey.acquisition.receivers.push_back({39., double(z)});
        mpi::Shots shots(MPI_COMM_WORLD, survey);

        // Generate two nonlinear records per owned shot. For recorded data,
        // read the range shots.local_shots() in the same gather order.
        std::vector<double> baseline(49*41, 1./(2.7*2.7)), monitor(baseline);
        std::vector<std::uint8_t> region(baseline.size());
        for (int x = 10; x <= 38; ++x) {
            for (int z = 8; z <= 32; ++z) {
                const double dx = (x-24.)/4, dz = (z-20.)/2.3;
                const double speed = 2.7-.05*std::exp(-.5*(dx*dx+dz*dz));
                monitor[41*x+z] = 1./(speed*speed);
                region[41*x+z] = 1;
            }
        }
        auto difference = shots.run({FieldAction::predict, monitor}).traces;
        auto original = shots.run({FieldAction::predict, baseline}).traces;
        for (std::size_t i = 0; i < difference.size(); ++i) difference[i] -= original[i];

        ChangeProblem<double> problem{baseline, .2, .02};
        problem.wave.active = region;
        problem.wave.storage = Storage::checkpoint;
        auto fit = shots.solve(problem, difference, {100, 1.e-6});
        const auto& cg = fit.solve;
        const double loss = 1000*(2.7-1/std::sqrt(baseline.front()+cg.x.at(24*41+20)));
        if (cg.status != "converged" || !(loss > 0 && loss < 50))
            throw std::runtime_error("Expected a converged, smoothed speed decrease");
        if (mpi::rank(MPI_COMM_WORLD) == 0)
            std::cout << "Iterations " << cg.residuals.size()-1 << ", relative residual "
                      << cg.true_residual/cg.residuals.front() << ", midpoint loss "
                      << loss << " m/s (prescribed 50 m/s)\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    // All objects borrowing MPI resources have gone out of scope.
    return MPI_Finalize();
}
