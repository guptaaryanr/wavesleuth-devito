# Numerical verification on CUDA

## Criteria fixed before running

Run the [mode suite](../../native/tests/test_modes.cpp) and
[pulse suite](../../native/tests/test_pulses.cpp) on both CUDA paths.
Supplying no argument still exercises the serial reference. Supplying
`cuda-baseline` or `cuda` selects a GPU path for the entire experiment.
An unavailable device returns 77 so CTest can report a skip.

Keep the [Phase 1 mode criteria](../phase1/modes.md) and
[pulse criteria](../phase1/pulses.md) unchanged. This includes
three-level space, time and loss refinement, the manufactured load
in a heterogeneous medium, two propagation directions, 4,000 intervals
of free evolution, the damped energy budget, transmitted and reflected
arrival times, pressure polarity and sponge attenuation. These compare
to analytical or independently evaluated discrete predictions.

The [CUDA suite](../../native/tests/test_cuda.cpp) also tests the highest
Dirichlet sine mode on 65 × 65 unit-spaced nodes at 99.9% of each
order's CFL limit. The sine product with mode indices (63, 63)
has eigenvalue $\lambda=8q(1+\alpha q)$, where
$q=\sin^2(63\pi/128)$ and $\alpha=0$ or $1/3$.
With unit speed, use the fully discrete pressure factor
$\cos(n\theta)$ with $\cos\theta=1-k^2\lambda/2$.
Through interval 400, require maximum absolute pressure error below
$10^{-10}$ in double precision or 0.005 in single precision. The
double limit follows the serial stability test. In single precision
the phase is sensitive to rounding near the repeated root. The scale
$8\times400\epsilon/|\sin\theta|$ is about 0.004. A speed making
the CFL number 101% of the limit must be rejected before stepping.

For complete shots use the [CPU regression budgets](../phase2/verification.md)
on each of the receiver traces, final field and snapshot stack separately.
Given $B=4\max(16,n_t-2)\epsilon$, require relative Euclidean error at
most $B$ and maximum absolute discrepancy at most $2B$ times the
reference peak. A zero array must remain zero. Compare each CUDA
variant against serial C++ and, when enabled, OpenMP. Keep the same
budgets in the experiment allowing fused multiply-add. A fused
operation rounds once where a separate product and sum round twice.
These budgets allow a few rounding errors per step while exposing
incorrect indexing and timing. Repeating the same device computation
in one build must reproduce its arrays exactly.

## Coverage

The shot matrix uses two precisions, two orders and all three boundary
conditions with unequal spacings and nonuniform speeds. This gives
42 cases per CUDA variant and precision. OpenMP uses two workers.

| Grid | Levels | Acquisition | Saved planes |
|---|---:|---|---|
| 5 × 5 | 3 | Simultaneous | Yes |
| 5 × 35 | 29 | Sequential | Yes |
| 37 × 5 | 26 | Sequential | No |
| 31 × 33 | 46 | Simultaneous, dense | Yes |
| 32 × 64 | 71 | Sequential | Yes |
| 65 × 67 | 97 | Simultaneous | No |
| 32 × 64, decimal spacing | 71 | Sequential | Yes |

The dimensions span a minimal stencil, thin grids, partial blocks
along each axis and full blocks. Sparse coordinates include duplicate
sources and receivers, an exact upper corner, fractional points in
the sponge and a source touching a fixed wall. The dense case places
257 additional loads on the same four nodes and samples 263 receivers.
On this grid, change models, reject an invalid model, reuse output
buffers as velocity inputs and disable and restore sampling. Check the
bytes of every requested array on replay.

The near-limit test swaps the two starting planes through their borrowed
views and moves the stepper before propagation. The unstable model and
nonfinite load must leave the valid state intact. A finite initial field
at the numerical range limit must cause an overflow exception during
the update. Reset and check recovery from rest. The
[two shot overflow controls](../phase2/verification.md#test-design)
separately exercise injection and propagation, with the only receiver
away from the offending node. Verify a subsequent healthy shot exactly.

For device debugging, `wavesleuth_test_cuda --quick` keeps the geometry,
boundary and precision matrix, limits the shots to five time levels
and shortens the near-CFL check to five intervals. Full CTest uses
the original lengths. Passing `cuda-baseline` or `cuda` instead runs
the full matrix for just that implementation.

### Experimental launch checks

The `cuda-baseline` suite also exercises the benchmark launch controls.
These comparisons are separate from the 42 cases above. On the dense
31 × 33 grid, select a 32 × 8 shared-memory tile, a transposed mapping
and a fused source and receiver kernel in turn. Both dimensions leave
partial blocks. The fused kernel must make the source updates visible
to all readers and cover 263 receivers with 128 threads. For each launch,
compare traces, final fields and snapshots against the serial reference
with both precisions, both orders and all three boundaries.

A separate 65,537 × 5 test sets one x row per block and 32 lanes along z.
The grid caps the block-row count at 65,535. Blocks 0 and 1 must load
a second shared tile for rows 65,535 and 65,536. With zero exterior
values, unit speed and spacing, set $k=1/4$ and $f=6$. The first
source kick at node $(65\,535,2)$ has amplitude $k^2$. The receiver at
$(65\,536,2)$ must see zero in trace row 1, then $a_1 k^4$ in row 2,
where $a_1=1$ or $4/3$ is the nearest-neighbour coefficient.
Only propagation can reach the receiver. Check the full trace against
the CPU and require this sample to agree with the prediction within
eight machine epsilons relative, allowing for the fourth-order division.

## Reproduction

The measurements used the [RTX 4070 Laptop GPU](hardware.md) on
WSL 2 with NVCC 13.3.73 and GCC 13.3. Set `CUDA_HOME` to the toolkit
root. The following Bash commands exercise both paths and change only
the device multiply-add contraction option between builds. CPU library
contraction stays off. The explicit runtime path is for the local
CUDA 13 toolkit layout.

```bash
set -e
export PATH="$CUDA_HOME/bin:$PATH"
export OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=2
for variant in audit fma; do
    dir=build/phase3/$variant
    fma=OFF
    if [ "$variant" = fma ]; then fma=ON; fi
    cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS_RELEASE="-O3 -march=native -DNDEBUG" \
        -DCMAKE_CUDA_ARCHITECTURES=89 -DWAVESLEUTH_ENABLE_CUDA=ON \
        -DWAVESLEUTH_ENABLE_OPENMP=ON -DWAVESLEUTH_CUDA_FMA="$fma" \
        -DCUDA_CUDART="$CUDA_HOME/lib/libcudart.so.13"
    cmake --build "$dir" -j2 --target wavesleuth_modes wavesleuth_pulses wavesleuth_test_cuda
    ctest --test-dir "$dir" -R cuda -V --no-tests=error
done
```

## Results on the GPU

Both CUDA paths in both builds passed the analytical tests without changes to the Phase 1
limits. Each pair below gives the measured order on successive grid or
time refinements, using relative $L^2$ error. The finest double-precision
spatial errors were 0.004214 and 0.00003418. Forward damping still
limited time accuracy to first order.

| Precision | Spatial order | FMA | Space | Time | Damped time |
|---|---:|---|---|---|---|
| FP64 | 2 | Both | 1.987, 1.997 | 1.908, 1.954 | 0.945, 0.973 |
| FP64 | 4 | Both | 3.903, 3.975 | 1.908, 1.954 | 0.947, 0.974 |
| FP32 | 2 | Both | 1.987, 1.997 | 1.908, 1.960 | 0.945, 0.976 |
| FP32 | 4 | Off | 3.903, 3.977 | 1.908, 1.951 | 0.947, 0.978 |
| FP32 | 4 | On | 3.903, 3.974 | 1.908, 1.951 | 0.947, 0.978 |

“Both” means the two runs round to the same displayed rates.
The table below gives the largest errors over the two orders. The
near-limit and 4,000-interval columns are maximum absolute pressure
errors against the discrete modes. Drift and loss defect are relative
to initial energy in the free and damped runs respectively.

| Precision | FMA | Near limit | 4,000 intervals | Energy drift | Loss defect |
|---|---|---:|---:|---:|---:|
| FP32 | Off | 1.58e−4 | 9.00e−6 | 3.54e−6 | 2.36e−7 |
| FP32 | On | 1.58e−4 | 9.21e−6 | 3.57e−6 | 3.68e−7 |
| FP64 | Off | 1.60e−13 | 1.46e−13 | 3.11e−15 | 1.33e−15 |
| FP64 | On | 1.61e−13 | 1.45e−13 | 3.00e−15 | 1.33e−15 |

Across both builds and directions, measured phase speeds differed from
the discrete symbol by at most 1.59e−8 in FP32 and 4.87e−14 in FP64.
The FP64 pulse checks gave a maximum arrival discrepancy of 0.0671
steps and a maximum relative waveform error of 0.00890. The measured
interface reflection and transmission factors were 0.20108 and 1.19995.
Both wall echoes reversed sign. At normal incidence the sponge returned
16.84% of the undamped late norm. Extending the layer changed the late
signal by 1.94% of that same norm, consistent with the
[serial experiment](../phase1/pulses.md#measurements).

### Rounding in complete shots

For each CUDA path with `--fmad=false`, all 42 configurations per precision matched the
serial and OpenMP arrays with zero numerical discrepancy. Replays
were byte-identical in each build. With `--fmad=true`, the two CPU
comparisons gave the same maxima below. Each column takes its own
maximum over the 42 cases. The peak ratio uses the largest absolute
reference value within that case.

| Precision | Output | Relative $L^2$ | Peak ratio | Maximum absolute error |
|---|---|---:|---:|---:|
| FP32 | Traces | 3.56e−7 | 2.58e−7 | 1.86e−9 |
| FP32 | Final field | 7.98e−7 | 8.55e−7 | 5.09e−11 |
| FP32 | Snapshots | 5.62e−7 | 3.85e−7 | 5.82e−11 |
| FP64 | Traces | 6.27e−16 | 6.61e−16 | 3.47e−18 |
| FP64 | Final field | 2.71e−15 | 2.31e−15 | 1.12e−19 |
| FP64 | Snapshots | 1.07e−15 | 9.87e−16 | 1.49e−19 |

The first six grids used $h_x=1/32$, $h_z=3/64$ and $k=1/128$.
Enabling contraction initially changed the traces but gave at most
7.49e−31 relative $L^2$ change in the FP32 final fields and zero
in FP64. Multiplication by $1/h_x^2$ or $k^2$ scales the binary
exponent exactly while the result remains normal. This can hide the
rounding effect of fusing a product with a sum. To investigate, repeat
the 32 × 64 case with $h_x=0.031$, $h_z=0.047$ and $k=0.008$,
keeping node counts, velocity, fractional positions and acceptance
limits fixed. The six extra cases produced every maximum relative
error in the table. Each comparison uses identical physical inputs on
CPU and GPU. The experiment shows sensitivity to coefficient choice.
Several instructions can contribute to the differences.

The experimental tiled, transposed and fused launches and the tall-grid
case also passed against the serial reference in both builds. All four
controls gave zero discrepancy with contraction off. The [guarded
build](diagnostics.md) repeated these checks with poisoned allocations.
The [application checks](comparison.md) include the Devito comparison.
