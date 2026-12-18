#include <wavesleuth/mpi/common.hpp>

#include <array>
#include <bit>
#include <cstdint>

namespace wavesleuth::mpi {

// Compare fields, never struct padding or pointers. Send coordinates in
// bounded blocks, independently of the number of grid cells or samples.
void require_survey(MPI_Comm comm, const ForwardConfig& cfg) {
    using Word = std::uint64_t;
    const auto bits = [](double x) { return std::bit_cast<Word>(x); };
    const auto& s = cfg.scheme;
    const auto& g = s.grid;
    const auto& a = cfg.acquisition;
    const std::array<Word, 15> header{
        g.shape.nx, g.shape.nz, bits(g.extent_x), bits(g.extent_z), bits(s.dt),
        Word(s.space_order), Word(s.boundary), s.sponge_width, bits(s.sponge_strength),
        cfg.nt, bits(cfg.frequency), a.sources.size(), a.receivers.size(), Word(a.mode),
        cfg.save_wavefield};
    auto reference = header;
    check(MPI_Bcast(reference.data(), int(reference.size()), MPI_UINT64_T, 0, comm));
    require_all(comm, reference == header, "Inconsistent MPI survey settings");
    bool same = true;
    for (const auto* points : {&a.sources, &a.receivers}) {
        for (std::size_t i = 0; i < points->size();) {
            std::array<Word, 512> coordinates;
            const auto count = std::min(points->size()-i, coordinates.size()/2);
            for (std::size_t j = 0; j < count; ++j) {
                coordinates[2*j] = bits((*points)[i+j].x);
                coordinates[2*j+1] = bits((*points)[i+j].z);
            }
            check(MPI_Bcast(coordinates.data(), int(2*count), MPI_UINT64_T, 0, comm));
            for (std::size_t j = 0; j < count; ++j) {
                same &= coordinates[2*j] == bits((*points)[i+j].x);
                same &= coordinates[2*j+1] == bits((*points)[i+j].z);
            }
            i += count;
        }
    }
    require_all(comm, same, "Inconsistent MPI survey coordinates");
}

}  // namespace wavesleuth::mpi
