# A roofline for the serial and OpenMP stencil

The useful question is how fast a complete solve can advance a **fixed**
grid while retaining the [numerical contract](verification.md). The
[hardware probes](hardware.md) give independent throughput and bandwidth
measurements. The [scaling sweep](scaling.md) times the actual solver.
No CPU performance counters were available in this WSL guest. The byte
counts and inferred bottlenecks below are models.

## Work per updated node

Count each scalar add, subtract, multiply or divide as one FLOP. In
[the fused loop](../../native/src/cpu.cpp), each second-order direction
needs two subtractions and one addition. Fourth order repeats these for
the far neighbours, then multiplies by 16, subtracts and divides by 12.
Scaling the two directions and summing takes three more operations.
The time numerator takes four, the denominator two, and dividing and
adding to the current pressure takes two.

| Order | Two directions | Scaling and sum | Time update | Total |
|---|---:|---:|---:|---:|
| 2 | 6 | 3 | 8 | 17 |
| 4 | 18 | 3 | 8 | 29 |

This is algorithmic work. Divides have higher cost than adds. Integer
addressing, strip logic, finite checks, acquisition, material conversion,
resets and barriers cost time but receive no FLOP credit. Rates use
the fourth-order zero-exterior sponge cases, which update every node.

With ideal row reuse a streaming sweep reads the current field once,
reads and overwrites the old field, and reads mass and damping once each.
At $b$ bytes per scalar this is $5b$ including the dirty writeback.
The old field is already read before writing. In the three-plane
reference a distinct cold destination can require a read for ownership,
raising the estimate to $6b$. These estimates assume the fields exceed
cache capacity. Repeated sweeps of a resident problem can have much
less main-memory traffic.

| Traffic assumption | Bytes/update FP32 / FP64 | Fourth-order FLOP/byte FP32 / FP64 |
|---|---:|---:|
| Two planes, ideal streaming reuse | 20 / 40 | 1.450 / 0.725 |
| Three planes with write allocation | 24 / 48 | 1.208 / 0.604 |
| Two planes, five separate current rows fetched per update | 36 / 72 | 0.806 / 0.403 |
| Two planes, all nine current loads served separately | 52 / 104 | 0.558 / 0.279 |

The last row describes load demand before reuse. Cache lines also
transfer unused neighbours in a strided loop. At 2,048 columns the
five current rows plus the old, mass and damping rows occupy 64 KiB in
float32 or 128 KiB in float64. This exceeds L1d but fits the reported
L2. Row reuse can therefore occur below L1. A separate Laplacian adds
at least a write and a read of another grid. Its measured penalty on a
large square was [1.71× in float32](layout.md). The resulting slowdown
need not equal a simple byte ratio.

## Ceilings and observations

Let $I=29/(5b)$ and let $B$ be bandwidth in decimal GB/s. The roof is
$P(I)=\min(P_{\rm compute}, B I)$ in GFLOP/s. The model's optimistic
all-core FP32 FMA estimate is 1,545.6 GFLOP/s at simultaneous individual
maximum turbo frequencies. Even the nominal memory interface estimate
of 119.47 GB/s would give only 173.2 GFLOP/s at $I=1.45$.
Use measured values for a more relevant comparison.

The triad reports useful traffic, 12 bytes per float32 result. If ordinary
stores incur a destination read, the corresponding stream is 16 bytes.
The table shows both bandwidth conventions. The stencil is modelled at
20 bytes per node in either comparison. The first ceiling is a useful
bandwidth proxy, the second estimates total physical transfer capacity.
Neither is a measured DRAM counter. The register FMA control measures
a compute ceiling for this instruction mix only in the ideal case where
each arithmetic operation can run at the FMA rate.

| Workers | Measured FMA GFLOP/s | Useful GB/s | Modelled GB/s with allocation | FP32 bandwidth roofs GFLOP/s | 2048² actual GFLOP/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 69.79 | 16.69 | 22.25 | 24.2–32.3 | 18.57 serial |
| 4 | 247.91 | 47.44 | 63.26 | 68.8–91.7 | 48.74 |
| 8 | 221.30 | 43.11 | 57.48 | 62.5–83.3 | 37.28 |
| 11 | 313.73 | 49.81 | 66.41 | 72.2–96.3 | 24.75 |

The measured four-worker crossover is $247.91/63.26=3.92$ FLOP/byte
under the write-allocation model. Both stencil intensities are below it.
For float64, assuming half the FP32 FMA lane rate gives a **modelled**
four-worker arithmetic ceiling of 124 GFLOP/s. Its bandwidth roofs
are 34.4–45.9 GFLOP/s. The whole shot delivered 24.28 GFLOP/s.
The machine probe used default spin settings, the scaling run used
10,000 spins. Preemption, machine load and the different data streams
limit the precision of this comparison.

## Accounting for the gap

For 2048² × 48 updates there are 201,326,592 cell updates, 5.838 GFLOP
and an estimated 4.027 / 8.053 GB of stencil traffic. Whole-run effective
bandwidth is $5bN/T$. An independent `WaveStepper::set_velocity` benchmark
estimates the serial cost of validating and converting the model and
initialising the planes. Subtracting its median gives a rough upper
estimate for the remaining update rate. It includes the sparse work
and synchronisation and is sensitive to cache state.

| Precision | Four-worker time | Material + reset | Whole-run effective GB/s | After subtracting setup, GB/s |
|---|---:|---:|---:|---:|
| FP32 | 119.79 ms | 36.77 ms | 33.61 | 48.5 |
| FP64 | 240.46 ms | 46.49 ms | 33.49 | 41.5 |

* **Large grids.** Doubling the field width nearly doubles elapsed
  time at four workers. The adjusted rates approach the useful triad
  rate. This is consistent with substantial memory pressure and a
  material preparation cost of 31% and 19% of elapsed time. The useful
  bandwidth plateau at 4–11 workers and the decline in solver performance
  beyond four imply additional imbalance and scheduling costs.
* **Cache-resident grids.** The 320² float32 active set is 1.56 MiB.
  The four-worker result was only 13.3 GFLOP/s. Main-memory saturation
  is a poor explanation. The normal-valued [interior control](layout.md)
  reached 1,262 million updates/s on one worker, while the serial full
  320² wave reached 241 million. The [underflow control](../phase1/benchmark.md)
  and [matching-mode tests](devito.md) show a strong sensitivity to tiny
  amplitudes. Work near a moving front can cost more than the zero-valued
  rows. Three vector divides per fourth-order update, edge work and
  synchronisation also limit throughput. The timings cannot uniquely
  separate instruction latency from throughput.
* **Very small grids and full teams.** The [coordination control](scaling.md)
  measured 1.61 ms per pair of joins on 22 workers. Multiplying by
  120 gives 193 ms, close to the measured 201 ms float32 shot on 64².
  At four workers the same estimate is 0.28 ms. A small problem cannot
  amortise long waits.

Spatial tiles failed to provide a reliable win on square grids.
Large streaming problems have a clear byte cost, but the observed
plateau also includes serial setup and team imbalance. A time tile would
need a growing halo and preserve source, sampling and snapshot times.
The present results favour addressing setup and scheduling first.
