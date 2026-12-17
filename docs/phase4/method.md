# From one stencil to a population

Let a level request \(C\) ordered circles \((x_c,z_c,r_c,v_c)\) and
let \(G\) be the number of independently recorded gathers. Sequential
acquisition has one gather per source. Simultaneous acquisition has
one gather containing the sum of all kicks. A job \(j=cG+g\) owns
two time levels, one gather's trace and no other mutable grid. All
gathers for \(c\) read the same mass plane. Build it once, directly from

\[
 m_{c,ij}=\begin{cases}
 1/v_c^2 &(x_i-x_c)^2+(z_j-z_c)^2\le r_c^2,\\
 1/v_b^2 &\text{otherwise}.
 \end{cases}
\]

This avoids writing a velocity plane only to replace it with mass.
Use the grid's endpoint-inclusive coordinates and retain the field
precision for geometry, squared velocity and reciprocal. The radius
squared is rounded from the scalar parameter. A job uses the
[verified recurrence](../phase3/method.md). Its step \(n+1\) depends
on the full field after injection at step \(n\). No neighbouring job
can change those values. The next refinement grid depends on ranked
scores, so stop at that dependency.

## Objective

Let \(x\) denote observations and \(y\) predictions. For differential
data subtract the same background from each in field precision **before**
promotion to double. Keep the inclusive time window from the stored time
axis. If requested, divide each gather/receiver channel independently
by \(\max(\sqrt{\sum_t a_t^2},\epsilon)\) for each of the two arrays,
where \(\epsilon=10^{-12}\). Now reduce across all retained samples,

\[
 A=\sum x^2,\quad B=\sum y^2,\quad D=\sum (x-y)^2,\quad P=\sum xy,
 \qquad
 J_2=\frac{D}{A+\epsilon},\quad
 J_{\rm corr}=1-\frac{P}{\sqrt A\sqrt B+\epsilon}.
\]

Compute the residual directly. A subtraction of energies loses precision
when a trial nearly matches. Correlation is global, with no mean removal
or clipping. Two zero arrays have scores zero and one respectively.
The [original definitions](../../src/wavesleuth_devito/scoring.py)
remain the independent control. Cache the pair \((J_2,J_{\rm corr})\)
for a fixed survey, target and window. Priors and metric selection
depend on the request and are applied after lookup.

## Execution and ownership

The [C++ session](../../native/include/wavesleuth/batch.hpp) takes a
snapshot of a solver's survey and objective inputs. It owns the plans,
buffers and score cache for one inversion. A session needs exclusive use
during evaluation. The [binding](../../native/bindings/python.cpp)
serialises calls on that session with the Python lock released. Returned
arrays own their results and may outlive it.

1. `grid` enumerates z, x, radius and velocity, with velocity varying
   fastest. `evaluate` accepts an arbitrary list. Apply the remaining
   candidate budget to this sequence before looking up keys. Round
   coordinates and parameters to eight decimal places, treating signed
   zeros as equal. The first request for a key supplies its model.
   Matching requests share its scores, including within one submission.
   Distinct keys producing the same raster retain the original accounting.
2. Assemble a compact list of misses. Restrict chunk size by the supplied
   capacity, search budget and available workspace. One slot holds one
   mass plane, two planes per gather, predicted traces, an inclusion
   descriptor and a pair of scores. Fixed buffers hold the axes, damping,
   sparse stencils, wavelet, observed traces, optional background and a
   status flag. [Byte counts and limits](throughput.md#batch-size-and-memory)
   exclude extracted output, host results, solver and driver overhead.
   Fail if a single slot cannot fit. CPU accounting reserves the same
   descriptor and status allowance as CUDA.
3. Rebuild only active slots for each chunk. A sampled speed must pass
   the application's 0.85 CFL screen and the stencil stability checks in
   both physical and stored arithmetic. A circle too small to include any
   node leaves the validated background unchanged. Separate rounding of
   the squared offsets fixes inclusion at the circle boundary, even with
   optional CUDA contraction in the wave update.
4. Compute both data terms once for each miss. Apply each request's
   reference penalty $w[(p-p_0)/\max(|p_0|,10^{-12})]^2$ for radius
   and velocity. Stable sort the selected total score. Commit results to
   the cache and charge the budget after all chunks succeed. Failed
   validation costs no budget. Returning a score to the application
   never requires sending the wavefield or predicted traces.
5. Python supplies the next grid after ranking the current level.
   The joint search uses its native winner to place the next centre.
   Staged search submits a grid per parent and retains the existing
   cross-parent top-K selection, stage preferences and final refinement.
   Python constructs the same public records, maps, uncertainty and
   physical scores as the individual approach. There are no Python
   callbacks within a native submission.

## CPU

[The CPU implementation](../../native/src/batch_cpu.cpp) shares the
[SIMD row update](../../native/src/stencil.hpp) with a single simulation.
A single OpenMP team handles rasterisation, field reset, time stepping
and candidate reductions. It respects the requested limit, available
processors and OpenMP thread limit. An existing parallel region forces
one worker. Workers adopt and restore the caller's floating-point mode.

* `serial` loops over candidates then gathers.
* `candidates` gives each worker complete models. `shots` gives each
  worker gather indices, sweeping the models for those indices. Neither
  requires inter-worker communication while a job advances. Team sizes
  are capped at the number of active candidates or gathers respectively.
* `spatial` distributes x rows of one job. `hybrid` distributes a
  flattened set of job and row pairs. Both use a barrier before sparse
  injection and recording and another before the next time step.

The four parallel modes share out the final scores by candidate. Each
score visits channels in order. Stable selection preserves the earliest
exact minimum independent of the order workers finish.

## CUDA

[The GPU implementation](../../native/src/batch_cuda.cuh) keeps a single
nonblocking stream and reuses its allocations and events. Each candidate
uploads four field scalars. A device kernel rasterises all active masses.
The update launches 32 × 8 thread blocks over z and x, with the job in
the third grid dimension. Groups exceeding that grid dimension advance
in independent slices. Each job records in a separate 128-thread block.
One lane adds sources in order. A block barrier precedes receiver reads.
Stream ordering enforces time dependencies without a host wait per step.

One 128-lane block per candidate walks channels with stride 128 and
combines partial sums through a fixed shared-memory tree. The [reduction
study](reductions.md) explains why both field types use double sums.
For each chunk, download two doubles per miss, a shared status flag and
any requested raw traces, then wait for completion. A later call may
switch metric and reuse scores. A trace request for a prior cache hit
is rejected because the session no longer owns that prediction.

The wave update fixes the first rounded product in each sum of two
products. This prevents the compiler from choosing opposite contractions
for single and batched CUDA calls. The default disables contraction.
A separate build with `WAVESLEUTH_CUDA_FMA=ON` enables it for arithmetic
experiments. Fused and unfused inversions may follow different refinements
when small trace changes alter a ranking.
