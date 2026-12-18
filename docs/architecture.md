# Engine and application

[World generation](../src/wavesleuth_devito/world.py) and
[geometry](../src/wavesleuth_devito/geometry.py) describe the medium
and acquisition. [Simulation](../src/wavesleuth_devito/simulation.py)
validates the configuration, creates a reusable forward engine and
adds seeded measurement errors to observations. The [backend registry](../src/wavesleuth_devito/backends/__init__.py)
selects Devito or the compiled extension explicitly. A missing backend
is an error. The [Devito implementation](../src/wavesleuth_devito/backends/devito.py)
builds its own symbolic operator. It shares the survey convention with
C++ while remaining independent of its stencil and working memory.

[Search policy](../src/wavesleuth_devito/inversion.py) chooses levels,
budgets and refinements. A solver call advances a complete survey.
Circle populations also move rasterisation, per-candidate prediction,
trace reduction and ranking into C++ or CUDA. The [inversion guide](inversion.md)
covers the dependency between levels and the individual search controls.
Python keeps the experiment, analysis and presentation code. In particular,
[challenge.py](../src/wavesleuth_devito/challenge.py) owns challenge runs,
[experiments.py](../src/wavesleuth_devito/experiments.py) handles demos
and acquisition comparisons, and [report.py](../src/wavesleuth_devito/report.py)
can reuse their figures or render from stored inputs.

## Serial C++ interfaces

The [public C++ header](../native/include/wavesleuth/acoustic.hpp) has
two levels. Both accept `float` or `double`. Each field has `nx * nz`
contiguous values with index `ix * nz + iz`. The lengths span the first
and last nodes, so each spacing uses the corresponding node count minus
one. Use at least five nodes per axis.

* `WaveStepper<Real>` takes a grid, time step, spatial order and boundary
  through `Scheme`. Call `set_velocity` to validate the material and start
  at rest. For an initial-value problem, `reset(u0, u1)` accepts the first
  two fields. Then `advance(s)` advances one interval with an optional
  dense source density. The read-only `previous()` and `current()` spans
  are valid until the next mutation or destruction.
* `ForwardSolver<Real>` adds shot geometry, Ricker samples, record length
  and the choice of saved fields. Use `run(velocity, result)` once per
  candidate model. Simultaneous sources share a field. Sequential shots
  restart from rest in input order. One time series is shared by all
  sources. Reuse the same `ForwardResult<Real>` to retain output capacity.

In the [implementation](../native/src/acoustic.cpp), a solver owns its
workspace, supports moves and disallows copies. Use one caller per C++
instance. Three vectors rotate by swapping ownership. Material changes
use the spare plane to stage squared slowness, leaving the previous model
intact on validation failure. Damping occupies one more plane. Source and
receiver indices and weights are computed once. The step loop has no
heap allocations or virtual calls. Only requested frames and the final
plane of the last gather are copied out. The caller owns those copies
and all traces. See the [allocation counters](propagation-performance.md) for repeated runs.

## Python interface

Use `simulate_world` for synthetic observations, `simulate_velocity_model`
for a supplied array or `simulate_traces_for_velocity_model` for traces alone.
Reuse a `ForwardTraceEngine` across models with fixed acquisition. To check
a survey before running, `estimate_cfl` and `validate_stability` in
[simulation.py](../src/wavesleuth_devito/simulation.py) accept the world and
an optional velocity array. Acquisition and geometric searches use
float32. Field reconstruction uses float64. The direct binding supports both.

```python
from dataclasses import asdict
import numpy as np
import wavesleuth_native
from wavesleuth_devito.backends import ForwardConfig
from wavesleuth_devito.challenge import make_challenge_world
from wavesleuth_devito.simulation import ForwardTraceEngine
from wavesleuth_devito.world import velocity_model_from_world

world, _ = make_challenge_world("circle-easy")
v = velocity_model_from_world(world)
engine = ForwardTraceEngine(world, backend="native", save_wavefield=True)
result = engine.run(v)
print(result.backend, result.receiver_traces.shape)  # native (3, 360, 10)

config = ForwardConfig.from_world(world, save_wavefield=True)
solver = wavesleuth_native.Forward64(**asdict(config))
traces, final, frames = solver.propagate(v.astype(np.float64))
print(traces.dtype, final.shape, frames.shape)  # float64 (52, 52) (12, 52, 52)
```

The [binding](../native/bindings/python.cpp) borrows an aligned,
C-contiguous, native-endian array of the exact solver precision and grid
shape. Read-only inputs work. Keep the buffer unchanged during the call.
The GIL is released during propagation. A mutex serialises calls on one
instance. Each output array owns its moved vector through a NumPy base
capsule, so it survives the next call and destruction of the solver.

Direct traces are `(gather, time, receiver)`. The application removes a
singleton gather dimension. Saved fields have shapes `(nx, nz)` and
`(frame, nx, nz)` with stride `max(1, nt // 12)` starting at field zero.
Both are `None` when disabled. Clean row $n$ samples field $n+1$ after
injection.

## Differentiating a survey

The [field operator](../native/include/wavesleuth/adjoint.hpp) borrows
a trace-only `ForwardSolver<T>` and the arrays in a `FieldRequest<T>`.
Its model input `m` is squared slowness. With the survey above, compare
the [two sides of the transpose identity](verification.md#discrete-jacobian-and-gradient)
and compute a least-squares gradient at a uniform background.

```python
config = ForwardConfig.from_world(world, save_wavefield=False)
solver = wavesleuth_native.Forward64(**asdict(config), execution="native")
m = np.full(config.shape, 1 / 1.5**2)
predicted = solver.predict_mass(m)
w = predicted - traces
direction = np.random.default_rng(7).standard_normal(m.shape)
lhs = np.vdot(solver.jvp(m, direction), w)
rhs = np.vdot(direction, solver.vjp(m, w))
np.testing.assert_allclose(lhs, rhs, rtol=1e-10, atol=0)
fit = solver.loss_gradient(m, traces, storage="checkpoint")
print(fit["loss"], fit["gradient"].shape, fit["stats"])
```

Keep the gather dimension even for a single shot. `loss_gradient`
returns predictions, raw residuals, a scalar loss, a model gradient
and work counters. Optional `weights` multiply the residual sample by
sample. On both reverse calls a Boolean `active` grid projects the
returned gradient. Zero the same entries of the input direction before
`jvp` when testing a restricted model. The [optimiser](../src/wavesleuth_devito/field.py)
owns the bounds, scaling and line search.

The [CPU implementation](../native/src/adjoint.cpp) uses the existing
row stencil on each shot. With `execution="openmp"` set `threads` on
the call to distribute independent shots. Workers have private fields
and disjoint trace rows. Sum shot gradients in acquisition order after
each group finishes. The [storage policy](performance.md#reverse-mode-storage)
determines how many shot workspaces fit in `memory_bytes`.

With `execution="cuda"` the [device implementation](../native/src/adjoint_cuda.cuh)
advances one shot at a time using the solver's stream and resident
survey. The tangent rolls three incident planes. Reverse calls require
`storage="full"` and reuse one shot history across gathers. Each
interaction overwrites the incident plane that has just reached its
last use. One writer applies sparse loads in order, even at overlapping
points. Dense updates and gradient accumulation run across grid cells.
Only completed results and the error flag return to the host.

## Matrix-free solves

The [C++ solver](../native/include/wavesleuth/krylov.hpp) takes a
linear map from one read-only span to one disjoint output span and an
optional inverse preconditioner with the same signature. A
[change problem](../native/include/wavesleuth/change.hpp) borrows the
survey, baseline, active mask and optional nonnegative diffusivity for
one call. The solver stores full model vectors and keeps the fixed
entries zero. Neither a dense Jacobian nor a sparse data Hessian is
needed. Continuing the survey example above, let the original traces
stand for the later observation and subtract the baseline prediction.

```python
settings = dict(smoothness=1.e-11, magnitude=1.e-10)
data = traces - predicted
change = solver.solve_change(m, data, max_iterations=8, **settings)
b = solver.vjp(m, data)
residual = b - solver.normal(m, change["delta_mass"], **settings)
np.testing.assert_allclose(np.linalg.norm(residual), change["true_residual"], rtol=1e-9)
print(change["status"], change["stats"])
```

Each normal application uses one `jvp` and one `vjp`. Forming the load
uses one extra `vjp` and predicting the change uses one extra `jvp`.
With CUDA, these wave actions use the device and the Krylov model
vectors stay on the host. The wave memory limit applies to each wave
action. It excludes model vectors, traces, two face grids and the
optional reciprocal diagonal.

`normal`, `solve_change` and `solve_normal` accept three optional
arguments for [profiling nuisance parameters](numerics.md#separating-acquisition-errors-from-material-changes).
Pass a Boolean `observed` array in gather, time, receiver order.
Supply `nuisance` with a leading rank axis and `attenuation` of
that length together, both in the solver precision. The native
interface requires finite fillers for missing data. It checks
orthogonality and zero support on missing samples once per call.
For $N$ samples and rank $r$, checking the basis costs $O(Nr^2)$.
Each application costs $O(Nr)$ beyond the mask and uses one host
trace buffer plus $r$ coefficients. On CUDA the wave actions still
run on device. The C++ host applies the metric between them.

`solve_normal(m, rhs, **settings)` accepts a grid, projects it onto
the active cells and returns the solution as `x` with the same CG
diagnostics. No extra propagation is needed to form a load or
prediction. This supports resolution analysis without building a
dense covariance matrix.

For the [prior alone](../native/include/wavesleuth/diffusion.hpp),
`Diffusion32` and `Diffusion64` own the harmonic face weights. Use
`apply` for the stencil, `assemble` to save fixed compressed sparse rows
or `solve` for an implicit step. The latter supports serial, OpenMP and
[device-resident PCG](performance.md#device-resident-implicit-smoothing).

```python
d = np.ones((24, 32))
d[12:] = 0.1
op = wavesleuth_native.Diffusion64(d, dx=1., dz=.5)
y = np.random.default_rng(12).standard_normal(d.shape)
matrix = op.assemble(shift=1., scale=.75)
values, columns, offsets = matrix.csr()
np.testing.assert_allclose(matrix.apply(y), op.apply(y, shift=1., scale=.75))
step = op.solve(y, tau=.75, execution="native", rtol=1.e-10)
assert step["status"] == "converged"
assert np.linalg.norm(matrix.apply(step["x"])-y) <= 1.e-10*np.linalg.norm(y)
```

## SIMD and OpenMP

The [stepper](../native/src/acoustic.cpp) implements the
[derived update](numerics.md) and dense forcing. The CPU paths
specialise the source-free step between sparse kicks.
Velocity and damping may vary at every node. Order selects a template
once per shot. Fixed-radius interior segments have no ghost tests.
The narrow strips use the actual zero-extension or odd wall closure.
The width cap, wavelet and acquisition tables are shared with the
reference. A single `record` routine performs injection, interpolation
and optional field copies in the original order.

The [CPU loop](../native/src/cpu.cpp) reads neighbours only from the
current plane. It reads the previous plane at the centre alone, then
overwrites that same element. This removes a destination stream and
reduces the active set to four planes including material and damping.
The fifth allocated plane still stages material updates. A call to
`set_velocity` validates before result resize, including when a caller
passes a view into the prior result. Reuse one solver and caller-owned
result per C++ worker group. The Python binding retains its per-instance
lock and returns independent arrays.

The production OpenMP loop uses one team per shot, contiguous static x
ranges and unit-stride z loops. It requires two joins per update. First
finish every row and reduce the integer error flag. The primary thread
then injects even overlapping sources in input order, samples and saves.
A second barrier publishes the new plane before each worker exchanges
its private pointers. All workers agree on termination. Exceptions
leave from the caller after the team has joined. Pool threads temporarily
adopt the caller's floating-point environment and restore their own at
exit. This matters when mixing libraries that change underflow behaviour.

Material conversion, initialisation, resets and sparse work remain serial.
The guest exposes a single NUMA node. Vector initialisation first touches
the workspace on the caller. The [machine probe](performance.md) also tests
parallel first touch for the streaming arrays. There is no cross-node
placement study on this host. Calls from an active OpenMP team use the
optimised serial path to avoid creating another team. Independent Python
threads or processes can still oversubscribe the CPU. Use one outer
caller per team, limit unrelated BLAS threads and set the environment
before importing the extension. The library leaves the OpenMP team
size and affinity policy under caller control.

## CUDA shots

[CUDA C++](../native/src/cuda.cu) implements both orders in float
and double. `cuda-baseline` prepares the squared slowness on the host
using the [serial checks](../native/src/acoustic.cpp). It uploads that
plane once per run and uses three kernels per update. A single ordered
writer injects, followed by parallel sampling across receivers.

`cuda` uploads the velocity into the device mass buffer. Each thread
reads one speed and replaces it with the squared slowness in field
precision. Reject nonpositive or nonfinite input, overflowing squares,
nonnormal mass and an unrepresentable damped denominator. For the
same physical and rounded-coefficient stability limits as on the CPU,
let $a=\sqrt{h_x^{-2}+h_z^{-2}}$ and use hats for coefficients rounded
to the field precision. Require both inequalities at every point

$$
v_i k a < L,\qquad
\frac{\sqrt{\widehat{k^2}}}{\sqrt{m_i}}
\sqrt{\widehat{h_x^{-2}}+\widehat{h_z^{-2}}}< L,\qquad
L=\begin{cases}1 & q=2\\\sqrt{3/4}& q=4.\end{cases}
$$

The largest left sides occur at the largest velocity and smallest
stored mass respectively. A failed comparison sets one atomic flag,
so no floating-point reduction or altered summation order is needed.
Reading back the flag before resizing outputs rejects invalid models
and allows the input to alias a previous result. A second flag check
at the end covers updates, source sums and receiver interpolation,
including nonfinite values away from receivers. Flags remain set until
checked. The CPU and GPU check the same conditions in double precision.

The [measurements](propagation-performance.md) favoured 32 × 8 cached blocks with
one combined acquisition kernel. One thread writes the sparse kicks.
All 128 threads in this **single block** cross a barrier, then read the
updated field and distribute receivers by stride. Each output belongs
to one lane. More blocks would require a different synchronisation
scheme. This choice suits sparse surveys. A very large number of
sources or receivers may warrant grouping the kicks by node or keeping
the separate multi-block sampler. Disabling sampling launches only
injection after the stencil.

The alternative tiled kernel stages a rectangle of the current
field including the halo. Even lanes outside the grid load their
assigned tile slots and reach the barrier. Tiles with an exterior
halo load zeros. The stencil still resolves an odd reflection at
fixed walls. All threads finish reading shared storage before the
next grid-stride iteration overwrites it. Shared data never passes
between blocks.

### Ownership and transfers

A movable, non-copyable solver owns its CUDA workspace. Allocation
failure releases previously acquired buffers. The workspace remembers
the device current at construction and uses a private nonblocking
stream. A call on a different host thread temporarily selects that
device and restores the previous selection. Each launch is checked.
Stream completion checks asynchronous errors and a scope guard drains
outstanding copies on exceptional exits. The Python binding serialises
access to one instance while releasing the GIL, so independent instances
can run together. Each returned array owns its storage through a capsule.
Keep the borrowed input unchanged until the call returns.

Let $N=n_x n_z$, $G$ be gather count, $S,R$ the numbers of sources
and receivers, $F$ the saved frame count and $b$ the scalar width.
One complete-shot workspace requests the following payload in bytes
on this 64-bit host, excluding CUDA context, allocator overhead and
optional diagnostic padding.

$$
 b(4N+n_t+Gn_tR+FN)+(S+R)(32+4b)+4 .
$$

The four planes are mass, damping and two time levels. Other buffers hold
the wavelet, receiver traces, optional snapshots, four index/weight pairs
per point and the error flag. The final field reuses the current plane.
Damping, source/receiver tables and wavelet transfer at construction.
The optimised shot solver releases its host damping plane after upload.
The baseline keeps damping and a mass staging plane on the host.

At 2048² with 48 updates, one source, ten receivers and no saved frames
the request is **67,111,596 bytes** in FP32 and **134,222,836** in FP64.
Saving the 13 frames adds 208 MiB or 416 MiB. Each run uploads one
$bN$ plane and downloads $bGn_tR$ trace bytes, four flag bytes at
completion and four more during optimised validation. Saving fields
adds $b(F+1)N$ bytes of output. There are no intermediate wave
transfers in the shot loop. A sequential survey reuses the same planes
for every gather. The optional no-sampling mode skips recording and
downloading traces while retaining capacity.

The separate dense `WaveStepper` interface serves validation. It keeps
the five host planes for views, reloads mass and initial levels after
reset, and returns a host plane on each advance. An optional forcing
term uses a fifth device plane allocated on demand. That interface
necessarily synchronises per step. Benchmark full shots through
`ForwardSolver`.

### Memory measured on the laptop

The following independent check sampled `cudaMemGetInfo` before constructing
`cuda`, after construction, after each of three calls and after deletion.
Free memory fell by 66 MiB (FP32) or 130 MiB (FP64) with traces alone.
With frames it fell by 274 or 546 MiB. Each delta remained unchanged
across calls and returned to zero on deletion. The roughly 2 MiB above
payload is consistent with allocation granularity. The probe measures
device-wide changes, so other processes could affect it.

## Population evaluation

Let a level request $C$ ordered circles $(x_c,z_c,r_c,v_c)$ and
let $G$ be the number of independently recorded gathers. Sequential
acquisition has one gather per source. Simultaneous acquisition has
one gather containing the sum of all kicks. A job $j=cG+g$ owns
two time levels, one gather's trace and no other mutable grid. All
gathers for $c$ read the same mass plane. Build it once, directly from

$$
 m_{c,ij}=\begin{cases}
 1/v_c^2 &(x_i-x_c)^2+(z_j-z_c)^2\le r_c^2,\\
 1/v_b^2 &\text{otherwise}.
 \end{cases}
$$

This avoids writing a velocity plane only to replace it with mass.
Use the grid's endpoint-inclusive coordinates and retain the field
precision for geometry, squared velocity and reciprocal. The radius
squared is rounded from the scalar parameter. A job uses the
[verified recurrence](numerics.md). Its step $n+1$ depends
on the full field after injection at step $n$. No neighbouring job
can change those values. The next refinement grid depends on ranked
scores, so stop at that dependency.

### Execution and ownership

The [C++ session](../native/include/wavesleuth/batch.hpp) takes a
snapshot of a solver's survey and objective inputs. It owns the plans,
buffers and score cache for one inversion. A session needs exclusive use
during evaluation. The [binding](../native/bindings/python.cpp)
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
   status flag. [Byte counts and limits](population-performance.md)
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

### CPU

[The CPU implementation](../native/src/batch_cpu.cpp) shares the
[SIMD row update](../native/src/stencil.hpp) with a single simulation.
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

### CUDA

[The GPU implementation](../native/src/batch_cuda.cuh) keeps a single
nonblocking stream and reuses its allocations and events. Each candidate
uploads four field scalars. A device kernel rasterises all active masses.
The update launches 32 × 8 thread blocks over z and x, with the job in
the third grid dimension. Groups exceeding that grid dimension advance
in independent slices. Each job records in a separate 128-thread block.
One lane adds sources in order. A block barrier precedes receiver reads.
Stream ordering enforces time dependencies without a host wait per step.

One 128-lane block per candidate walks channels with stride 128 and
combines partial sums through a fixed shared-memory tree. The [reduction
study](population-performance.md) explains why both field types use double sums.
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

## Distributing shots and inverse solves

[`mpi::Shots`](../native/include/wavesleuth/mpi/shots.hpp) is a collective
FP64 interface for sequential, trace-only surveys. The application
initialises MPI with at least `MPI_THREAD_FUNNELED`. Construct and
destroy the shot object collectively, within the MPI lifetime. It
duplicates the supplied intracommunicator and uses its local rank
zero for solver control. Call the same operations in the same order
from the MPI thread on every member.

Given $s$ shots and $p$ ranks, each rank owns $\lfloor s/p\rfloor$
consecutive shots, with one extra on each of the first $s\bmod p$
ranks. `local_shots()` returns their first index and count. Sample
arrays use the usual gather, time, receiver order and contain exactly
`local_samples()` entries. Supply the full survey at construction
and a replicated squared-slowness grid at each call. Empty ranks
supply empty local records, participate in reductions and allocate
no wave workspace. The grid size and number of residual norms must
each fit an MPI signed int count.

| Operation | Additional inputs | Returned on every rank |
|---|---|---|
| `run` with `predict` or `jvp` | None for prediction, replicated direction for the tangent | Local predicted traces or tangents |
| `run` with `vjp` or `loss_gradient` | Local seeds or observations and optional loss weights | Summed gradient and, for loss, summed objective plus local traces and residuals |
| `normal` | Local trace metric, replicated direction | Regularised normal product |
| `solve` | Local differences and trace metric | Increment, convergence history and local prediction |

For $A_r=J_r P$ on rank $r$, write $P$ for extension by zero
outside the active model. With [data weights](numerics.md#separating-acquisition-errors-from-material-changes)
$W_r$ local to each partition, the equations are

$$
b=\sum_r A_r^T W_r d_r,\qquad
Hv=\sum_r A_r^T W_r A_r v+P^T(\lambda L+\mu I)P v.
$$

The observation mask and nuisance basis must be partitioned by
shot. Independent per-shot clock and gain terms fit this form.
Splitting a single clock shared across ranks into independently
fitted offsets would change the inverse problem.

[Distributed operations](../native/src/shots.cpp) use all-reductions
for public gradient and normal products. The [serial and distributed
systems](../native/src/change_system.hpp) share the data weighting,
prior and preconditioners. A full solve reduces the load to rank
zero and runs the existing CG or PCG there. Each application, including
true-residual checks, broadcasts one model direction and reduces
one model-sized data contribution. Add the prior once after summing.
A small command broadcast and a failure check accompany each product.
Only rank zero stores the Krylov recurrence, computes inner products
and decides when to stop. Summing inner products of replicated
vectors would multiply them by the rank count. Broadcast the completed
solution and diagnostics once, then predict local traces. No iteration
exchanges receiver records or wave histories.

Each active rank can use serial waves, an OpenMP team over its shots
or CUDA with full history. All MPI buffers are in host memory. Select
devices externally. `stats()` accumulates local wave time, peak wave
workspace, step counts, time inside collectives including waits, and
logical payload since construction or `reset_stats()`. Payload counts
one operand per collective per participant. Actual traffic depends on
the MPI implementation. Root vector work, trace weights, the solver
object and MPI storage are additional to the wave workspace.

Construction compares survey settings and coordinates across ranks.
At entry, a 64-bit fingerprint diagnoses mismatched model replicas
and controls without moving an extra grid. Callers remain responsible
for equality because fingerprints can collide. Ranks agree on local
application failures before reducing, and root-side CG errors release
workers waiting for a new direction. This protocol assumes a healthy
communicator and all processes alive.

The [shot tests](../native/tests/test_shots.cpp) check central
differences of traces and weighted loss, the global transpose identity,
normal symmetry, the prior, reconstructed fields and local predictions
against a single full survey. They include missing observations, partial
nuisance removal, uneven and empty partitions, subcommunicators, failed
rank-local input and reuse after errors. Expect numerical agreement to
tolerance since MPI can change the order of additions.

## Distributing independent experiments

[`mpi::ensemble`](../native/include/wavesleuth/mpi/ensemble.hpp)
borrows an intracommunicator and assigns a contiguous range of
global trial indices. With `block` each rank owns consecutive indices.
With `cyclic` rank $r$ takes offsets $r,r+p,\ldots$ from the start
of the batch. The counts are identical. Each callback fills a small
fixed-width row locally. Never enter MPI in a callback or seed its
random stream by rank. The [rare-event study](../benchmarks/monitoring/rare_events.py)
uses the cohort and within-cohort index, so changing rank count,
schedule or checkpoint boundaries preserves the experiment.

All ranks check matching arguments and local allocation success,
then work independently. One minimum reduction flags the first
failed or nonfinite trial. A successful batch gathers only scalar
results with `MPI_Gatherv`. The root restores index order for the
cyclic case. A batch of $n$ trials with $c$ columns needs $nc$
doubles on the root plus a second such buffer for cyclic reordering.
Local temporary storage is at most $\lceil n/p\rceil c$ doubles per
rank. Keep $nc\le\mathrm{INT\_MAX}$ and stream larger studies in
batches. Atomic checkpoints allow a new MPI job to resume completed
work after interruption. Recovery inside a failed MPI job is outside
this interface.

The separate [`wavesleuth_mpi` module](../native/bindings/mpi.cpp)
duplicates `MPI_COMM_WORLD`. Import it collectively on the main
Python thread. It requests `MPI_THREAD_FUNNELED` at initialisation
and registers cleanup at interpreter exit. If the application already
initialised MPI it retains ownership of finalisation. Matching calls
to `run(n, columns, callback, first=0, schedule="cyclic")` return
an ordered NumPy matrix on rank zero and `None` elsewhere. Broadcast
the root's Boolean checkpoint decision with `broadcast` and use
`agree` to propagate local preparation or I/O errors. Every process
must enter collective calls in the same order, including processes
without trials. See [the distributed build](build.md#distributed-execution)
and [the rank-count and restart checks](verification.md#rare-false-alarms).
