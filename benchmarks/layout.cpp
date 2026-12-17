// Standalone GCC experiment for the order-four acoustic interior.
// Build and measurement protocol in docs/phase2/layout.md.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <vector>

namespace {
using std::size_t;

// nx and nz count updated nodes. Two fixed nodes surround each edge.
struct Domain {
    const char* name;
    size_t nx, nz, sweeps;
};

template<class T>
struct Material { T mass, damping; };

template<class T>
struct Grid {
    size_t nx, nz, pitch;
    const T* mass;
    const T* damping;
    const Material<T>* packed;
    T ix2 = 625, iz2 = 1024, dt = T(0.003), dt2 = T(0.003 * 0.003);
};

template<class T>
inline T second(const T* u, size_t s) {
    const T near = (*(u - s) - *u) + (u[s] - *u);
    const T far = (*(u - 2 * s) - *u) + (u[2 * s] - *u);
    return (16 * near - far) / 12;
}

template<class T>
inline T laplace(Grid<T> g, const T* u) {
    return g.ix2 * second(u, g.pitch) + g.iz2 * second(u, 1);
}

template<class T>
inline T advance(Grid<T> g, T u, T old, T mass, T damping, T lap) {
    const T increment = mass * (u - old) + g.dt2 * lap;
    return u + increment / (mass + g.dt * damping);
}

enum class Kind { fused, overwrite, packed, strided, tile256, tile2048, split, padded, aligned };

template<class T>
using Sweep = void (*)(Grid<T>, const T*, T*, T*, T*);

// The same loop body is inlined into the alias, scalar and restricted controls.
template<Kind K, class T>
[[gnu::always_inline]] inline void interior(Grid<T> g, const T* u, T* old, T* out) {
    auto point = [&](size_t i) {
        const T m = K == Kind::packed ? g.packed[i].mass : g.mass[i];
        const T d = K == Kind::packed ? g.packed[i].damping : g.damping[i];
        T* destination = K == Kind::overwrite ? old : out;
        destination[i] = advance(g, u[i], old[i], m, d, laplace(g, u + i));
    };
    if constexpr (K == Kind::strided) {
        for (size_t z = 2; z < g.nz + 2; ++z)
            for (size_t x = 2; x < g.nx + 2; ++x)
                point(x * g.pitch + z);
    } else if constexpr (K == Kind::tile256 || K == Kind::tile2048) {
        constexpr size_t width = K == Kind::tile256 ? 256 : 2048;
        for (size_t bx = 2; bx < g.nx + 2; bx += 32)
            for (size_t bz = 2; bz < g.nz + 2; bz += width)
                for (size_t x = bx; x < std::min(bx + 32, g.nx + 2); ++x)
                    for (size_t z = bz; z < std::min(bz + width, g.nz + 2); ++z)
                        point(x * g.pitch + z);
    } else {
        for (size_t x = 2; x < g.nx + 2; ++x)
            for (size_t z = 2; z < g.nz + 2; ++z)
                point(x * g.pitch + z);
    }
}

// Prevent interprocedural specialisation, including inference of disjointness.
template<Kind K, class T>
[[gnu::noipa]] void sweep(Grid<T> g, const T* __restrict__ u, T* __restrict__ old,
                          T* __restrict__ out, T* __restrict__ tmp) {
    if constexpr (K == Kind::split) {
        for (size_t x = 2; x < g.nx + 2; ++x) {
            for (size_t z = 2; z < g.nz + 2; ++z) {
                const size_t i = x * g.pitch + z;
                tmp[i] = laplace(g, u + i);
            }
        }
        for (size_t x = 2; x < g.nx + 2; ++x) {
            for (size_t z = 2; z < g.nz + 2; ++z) {
                const size_t i = x * g.pitch + z;
                out[i] = advance(g, u[i], old[i], g.mass[i], g.damping[i], tmp[i]);
            }
        }
    } else {
        interior<K>(g, u, old, out);
    }
}

template<class T>
[[gnu::noipa]] void may_alias(Grid<T> g, const T* u, T* old, T* out, T*) {
    interior<Kind::fused>(g, u, old, out);
}

template<class T>
[[gnu::noipa, gnu::optimize("no-tree-vectorize")]]
void scalar(Grid<T> g, const T* __restrict__ u, T* __restrict__ old, T* __restrict__ out, T*) {
    interior<Kind::fused>(g, u, old, out);
}

template<class T>
auto storage(size_t n) {
    auto* p = static_cast<T*>(std::aligned_alloc(64, (n * sizeof(T) + 63) / 64 * 64));
    if (!p) throw std::bad_alloc{};
    return std::unique_ptr<T[], decltype(&std::free)>(p, std::free);
}

constexpr size_t rounds = 11;
using Samples = std::array<double, rounds>;

template<class T>
struct Variant {
    const char* name;
    Sweep<T> kernel;
    Kind kind = Kind::fused;
    Samples ns{};
};

// Every run uses the same logical fields regardless of physical pitch.
template<class T>
void measure(Domain domain, bool check_only) {
    using V = Variant<T>;
    std::array variants{
        V{"fused", sweep<Kind::fused, T>},
        V{"overwrite", sweep<Kind::overwrite, T>, Kind::overwrite},
        V{"may_alias", may_alias<T>},
        V{"scalar", scalar<T>},
        V{"strided", sweep<Kind::strided, T>},
        V{"packed", sweep<Kind::packed, T>, Kind::packed},
        V{"temporary", sweep<Kind::split, T>},
        V{"padded", sweep<Kind::fused, T>, Kind::padded},
        V{"aligned", sweep<Kind::fused, T>, Kind::aligned},
        V{"tile256", sweep<Kind::tile256, T>},
        V{"tile2048", sweep<Kind::tile2048, T>},
    };
    static_assert(variants.size() == rounds);
    const auto [name, nx, nz, steps] = domain;
    const size_t line = 64 / sizeof(T);
    const size_t padded = (nz + 4 + line - 1) / line * line;
    const size_t capacity = padded * (nx + 4) + line;
    auto a = storage<T>(capacity), b = storage<T>(capacity), c = storage<T>(capacity);
    auto m = storage<T>(capacity), d = storage<T>(capacity), temp = storage<T>(capacity);
    auto pairs = storage<Material<T>>(capacity);
    std::vector<T> expected_first(nx * nz), expected_last(nx * nz);

    auto pitch = [&](Kind k) { return k == Kind::padded || k == Kind::aligned ? padded : nz + 4; };
    auto run = [&](V& v, bool reference, bool verify) {
        const size_t offset = v.kind == Kind::aligned ? line - 2 : 0;
        T* old = a.get() + offset;
        T* u = b.get() + offset;
        T* out = c.get() + offset;
        const Grid<T> g{nx, nz, pitch(v.kind), m.get() + offset, d.get() + offset, pairs.get()};
        for (size_t x = 0; x < nx + 4; ++x) {
            for (size_t z = 0; z < nz + 4; ++z) {
                const auto i = x * g.pitch + z;
                const auto hash = static_cast<std::uint32_t>(x * (nz + 4) + z) * 2654435761u;
                const T value = T(1) + T(hash & 1023) / 32768;
                const bool edge = x < 2 || z < 2 || x >= nx + 2 || z >= nz + 2;
                u[i] = edge ? T(1) : value;
                old[i] = edge ? T(1) : value + T(int(hash >> 24) - 128) / 65536;
                out[i] = edge ? T(1) : std::numeric_limits<T>::quiet_NaN();
                const T mass = T(0.25) + T((hash >> 10) & 255) / 1024;
                const T damping = T(1) + T((hash >> 18) & 63) / 32;
                if (v.kind == Kind::packed) pairs[i] = {mass, damping};
                else { m[i + offset] = mass; d[i + offset] = damping; }
            }
        }
        auto step = [&] {
            v.kernel(g, u, old, out, temp.get());
            if (v.kind == Kind::overwrite) std::swap(old, u);
            else { std::swap(old, u); std::swap(u, out); }
        };
        auto compare = [&](std::vector<T>& expected) {
            for (size_t x = 0; x < nx; ++x) {
                for (size_t z = 0; z < nz; ++z) {
                    const T value = u[(x + 2) * g.pitch + z + 2];
                    auto& target = expected[x * nz + z];
                    if (reference) target = value;
                    if (!std::isnormal(value) || value != target) throw std::runtime_error(v.name);
                }
            }
        };

        step();  // Warm caches and verify the very first update outside timing.
        if (reference) {
            // Check the scalar control independently with the expanded stencil.
            const auto i = 7 * g.pitch + 11;
            const double centre = old[i];
            const auto derivative = [&](size_t s) {
                return (-30 * centre + 16 * (double(old[i - s]) + old[i + s])
                        - old[i - 2 * s] - old[i + 2 * s]) / 12;
            };
            const double lap = g.ix2 * derivative(g.pitch) + g.iz2 * derivative(1);
            const double exact = centre + (g.mass[i] * (centre - out[i]) + g.dt2 * lap)
                                         / (g.mass[i] + double(g.dt) * g.damping[i]);
            if (std::abs(u[i] - exact) > 64 * std::numeric_limits<T>::epsilon())
                throw std::runtime_error("Scalar control failed expanded stencil check");
        }
        if (verify) compare(expected_first);
        const auto start = std::chrono::steady_clock::now();
        for (size_t n = 0; n < steps; ++n) step();
        const auto stop = std::chrono::steady_clock::now();
        compare(expected_last);
        return std::chrono::duration<double, std::nano>(stop - start).count() / (steps * nx * nz);
    };

    V control{"control", scalar<T>};
    run(control, true, true);
    for (auto& v : variants) run(v, false, true);
    if (expected_first == expected_last || *std::min_element(expected_last.begin(), expected_last.end())
            == *std::max_element(expected_last.begin(), expected_last.end())) {
        throw std::runtime_error("Degenerate test field");
    }
    if (check_only) return;
    for (size_t r = 0; r < rounds; ++r) {
        for (size_t i = 0; i < variants.size(); ++i) {
            auto& v = variants[(i + r) % variants.size()];
            v.ns[r] = run(v, false, false);
        }
    }
    const auto& padding = *std::find_if(variants.begin(), variants.end(),
                                        [](auto v) { return v.kind == Kind::padded; });
    for (const auto& v : variants) {
        const auto& baseline = v.kind == Kind::aligned ? padding : variants[0];
        Samples sorted = v.ns, speedup;
        for (size_t i = 0; i < rounds; ++i) speedup[i] = baseline.ns[i] / v.ns[i];
        std::sort(sorted.begin(), sorted.end());
        std::sort(speedup.begin(), speedup.end());
        std::cout << name << ',' << 8 * sizeof(T) << ',' << nx << ',' << nz << ',' << pitch(v.kind)
                  << ',' << v.name << ',' << steps << ',' << rounds << ',' << sorted[2] << ','
                  << sorted[5] << ',' << sorted[8] << ',' << 1000 / sorted[5] << ','
                  << baseline.name << ',' << speedup[2] << ',' << speedup[5] << ',' << speedup[8] << '\n';
    }
}
}  // namespace

int main(int argc, char** argv) {
    const bool check = argc == 2 && std::string_view(argv[1]) == "--check";
    if (argc != 1 && !check) {
        std::cerr << "Usage: layout [--check]\n";
        return 2;
    }
    try {
        if (!check) {
            std::cout << std::setprecision(8)
                      << "case,bits,nx,nz,pitch,variant,sweeps,rounds,q1_ns,median_ns,q3_ns,"
                         "million_updates_s,control,q1_speedup,median_speedup,q3_speedup\n";
        }
        for (const auto domain : {Domain{"cache", 128, 192, 64}, Domain{"square", 1536, 1536, 2},
                                  Domain{"wide", 36, 65536, 2}}) {
            measure<float>(domain, check);
            measure<double>(domain, check);
        }
    } catch (const std::exception& e) {
        std::cerr << "Layout check failed for " << e.what() << '\n';
        return 1;
    }
}
