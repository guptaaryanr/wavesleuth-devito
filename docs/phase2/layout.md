# Serial stencil layout experiments

**Keep the z loop contiguous, vectorise it and fuse the Laplacian with
the update.** On the 1536² float32 interior, interchanging the loops cost
40× and materialising a Laplacian cost 1.71× in paired medians. Reusing
the older plane reduces the active footprint. Its speed benefit depended
on the workload. The evidence did not support mandatory row padding,
over-alignment, material interleaving or a fixed tile size.

## Reproduce

The [standalone benchmark](../../benchmarks/layout.cpp) needs GCC and
C++20. The [measurements](layout.csv) used GCC 13.3 on the Core Ultra 9
185H under WSL 2, pinned to guest CPU 2. Run with other workloads idle.
The guest can still experience host scheduling and frequency variation.

```bash
set -e
dir=build/phase2/layout
mkdir -p "$dir"
: > "$dir/vector.txt"
g++ -std=c++20 -O3 -march=native -ffp-contract=off -Wall -Wextra -Wpedantic \
    -fopt-info-vec-all="$dir/vector.txt" benchmarks/layout.cpp -o "$dir/layout"
objdump -d -C -M intel "$dir/layout" > "$dir/disassembly.txt"
taskset -c 2 "$dir/layout" > "$dir/layout.csv"
```

The run took about 30 seconds. Pass `--check` to skip the timed rounds.
Before collecting timings on a domain, each variant must reproduce **all
interior values** of the first and last planes of a non-vectorised control
exactly, with normal outputs. The control also checks one point against
the expanded fourth-order coefficients within 64 machine epsilons at unit
scale. A spatially constant or unchanged final field fails. All six cases
passed. Every timed sample also checked its final plane after stopping
the clock.

## What changes between runs

The unforced update uses the [Phase 1](../phase1/method.md) fourth-order
interior arithmetic in its original operation order. No fast math or
contraction. Set $h_x=0.04$, $h_z=1/32$, $k=0.003$ and fix two surrounding
nodes per side at unit pressure. A deterministic integer hash of each
logical index sets two different initial planes near one, squared slowness
in $[0.25,0.5)$ and loss in $[1,3)$. The full-domain variation exercises
every input without a travelling front of subnormal values. This isolates
interior work. The time excludes physical boundary handling, injection,
sampling, finite checks, allocation and field setup.

The same persistent allocations serve every variant. Restore the same
logical problem before each sample. Advance once to warm up and then time
the indicated number of updates of the entire interior, including pointer
swaps. Rotate the variant order through all 11 starting positions. Each
round contributes one time in nanoseconds per point and one ratio of
control time to variant time. The CSV reports medians and quartiles
(3rd, 6th and 9th of 11 sorted values), plus a rate derived from median
time. Ratios are paired within rounds. Quartiles describe variability
and do not establish confidence intervals.

| Updated interior | Sweeps | Active MiB, 32 / 64 bit | Fused ns/point, 32 / 64 bit | Fused million points/s, 32 / 64 bit |
|---|---:|---:|---:|---:|
| Cache, 128 × 192 | 64 | 0.49 / 0.99 | 0.793 / 2.490 | 1262 / 402 |
| Square, 1536 × 1536 | 2 | 45.23 / 90.47 | 1.353 / 2.752 | 739 / 363 |
| Wide, 36 × 65536 | 2 | 50.00 / 100.01 | 1.562 / 3.505 | 640 / 285 |

The active sizes count three time planes, squared slowness and damping,
including the two-node margins. The small case fits in the guest-reported
2 MiB L2. The other two have identical update counts and exceed the
24 MiB last-level cache. The wide case tests reuse across long rows.

## Paired median speedups

The `fused` control uses separate fields, restrict-qualified wave pointers,
three rotating time planes and z as the innermost index. A value above
one means faster. Only `aligned` changes control, using `padded` to isolate
the effect of the starting address at fixed pitch.

| Variant | Cache 32 | Cache 64 | Square 32 | Square 64 | Wide 32 | Wide 64 |
|---|---:|---:|---:|---:|---:|---:|
| `overwrite` | 1.001 | 0.999 | 1.059 | 0.929 | 1.110 | 1.095 |
| `may_alias` | 1.025 | 0.883 | 1.025 | 0.937 | 0.902 | 1.033 |
| `scalar` | 0.173 | 0.426 | 0.254 | 0.488 | 0.311 | 0.560 |
| `strided` | 0.184 | 0.574 | 0.025 | 0.048 | 0.320 | 0.552 |
| `packed` | 0.895 | 0.983 | 0.836 | 0.910 | 0.959 | 0.943 |
| `temporary` | 0.820 | 0.954 | 0.586 | 0.631 | 0.725 | 0.726 |
| `padded` | 1.008 | 1.001 | 1.038 | 1.078 | 1.001 | 0.997 |
| `aligned` | 1.003 | 0.919 | 0.956 | 0.985 | 0.985 | 0.939 |
| `tile256` | 1.023 | 0.994 | 0.853 | 0.898 | 1.122 | 1.201 |
| `tile2048` | 1.023 | 0.997 | 1.022 | 1.000 | 1.062 | 1.080 |

**Traversal and code generation.** GCC's report shows 32-byte vectors
for the fused inner loop. Its float32 assembly includes `vmovups`,
`vsubps`, `vaddps`, `vmulps` and three `vdivps` on YMM registers. Disabling
tree vectorisation in `scalar` produced scalar divisions and cost 1.79–5.79×.
The 29 arithmetic operations per point include three divides, so peak
FMA throughput alone is a poor prediction. The `strided` loop makes x
contiguous in iteration order but strides by a row in memory. Its float32
code still vectorises, using scalar loads and `vinsertps` to assemble XMM
vectors. Revisiting adjacent z values after 1,536 rows cost much more
than revisiting after only 36 rows. Vectorisation alone cannot recover
the lost locality.

**Aliasing and storage.** GCC's `noipa` attribute prevents specialising
a sweep for the caller. Removing `__restrict__` in `may_alias` caused GCC
to version the row loop for possible aliasing in both precisions. It
still used a vector path on these disjoint buffers. Five of six speedup
quartile intervals include unity. Retain the valid non-alias promise
without attributing a large independent gain to it. `packed` interleaves
mass and damping only. Its float32 code adds `vpermd` and `vblendps`
to separate lanes. No median improved. `padded` rounds row pitch up to
a 64-byte multiple. `aligned` then shifts each field to begin the first
updated z point of every row on a cache line, using the identical binary
loop. Neighbour loads at ±1 and ±2 still cross alignment boundaries.
Both variants' quartile intervals include unity in every case.

**Traffic.** With ideal reuse, four inputs and one output give five
scalar transfers per update before write allocation. `overwrite` reads
the old value once before replacing it, so it can avoid a separate
write-allocate read and touches four planes instead of five. This is
a 20% smaller active set even if the workspace still owns a spare plane.
The square float32 speedup interval was [1.020, 1.208], while square
float64 gave [0.887, 1.054]. Treat faster execution as conditional.
`temporary` writes a full Laplacian, reads it back and reads the current
plane again. Its large-case speedup intervals all lie below one. The
traffic counts are estimates, without hardware memory counters.

**Blocking.** The tiled loops visit 32 rows by 256 or 2,048 columns,
preserving unit stride inside each tile. The current stencil touches
five rows plus one each for the previous plane, mass, damping and output.
Those nine row spans total about 2.25 / 4.50 MiB on the wide grid,
versus 9 / 18 KiB over 256 columns before margins. The wide-grid median
improved with 256 columns but both quartile intervals cross one.
On the square grid, whose nine spans are only 54 / 108 KiB, the same
tiles slowed the medians. A tile wider than the row leaves the traversal
order unchanged. These results favour simple rows by default. Temporal
blocking would add dependencies across time and tile boundaries. Test
that cost only if whole-solver measurements show a sustained memory
limit after simpler changes.
