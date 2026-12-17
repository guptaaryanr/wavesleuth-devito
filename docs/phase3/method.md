# Mapping the discrete update to CUDA

The [Phase 1 equations and initial data](../phase1/method.md) fix the
arithmetic. Let \(p=u^{n-1}, u=u^n\), \(m=c^{-2}\), \(k=\Delta t\).
On one axis define \(d_j=(u_{-j}-u)+(u_{+j}-u)\). Use \(D=d_1\) at
order two and \(D=(16d_1-d_2)/12\) at order four. With the one-sided
time difference for damping, rearranging the discrete equation gives

\[
(m+k\eta)(u^{n+1}-u)=m(u-p)+k^2(D_x/h_x^2+D_z/h_z^2+f).
\]

The thread at \((x,z)\) reads neighbours only in the immutable current
plane. Its only use of the older plane is \(p_{xz}\), so the same thread
can replace that element in place. No other thread reads it in this
step. Reversing two pointers after acquisition thus implements time
rotation without copying. Missing neighbours are zero except for the
second neighbour across a Dirichlet wall, where the odd continuation
equals \(-u\). Both initial levels vanish on fixed walls and updates
and kicks there are excluded.

A source at a fractional coordinate has the four tensor-product linear
weights \(w_j\). Apply \(k^2s_n w_j/m_j\) to the new field *after*
damping, in input order even when stencils intersect. Row \(n\) at a
receiver is the weighted sum on this resulting field. A kernel boundary
in the same stream publishes the complete new field before sampling.
The two trace endpoint rows and unsimulated initial snapshots start at
zero. Only the last gather supplies field images.

The baseline maps increasing thread x to contiguous z. An incomplete
block clips accesses against the actual extents. A grid-stride loop in
the slow direction also handles grids needing more than 65,535 rows of
blocks. The design to test is that on-chip reuse of the current plane
can reduce repeated loads. It must repay explicit halo work and barriers
against a cache that may already provide that reuse. The end-to-end
comparison also needs the cost of preparing material, launching sparse
kernels, transferring outputs and waiting for completion.

## Two implementations

[CUDA C++](../../native/src/cuda.cu) implements both orders in float
and double. `cuda-baseline` prepares the squared slowness on the host
using the [serial checks](../../native/src/acoustic.cpp). It uploads that
plane once per run and uses three kernels per update. A single ordered
writer injects, followed by parallel sampling across receivers.

`cuda` uploads the velocity into the device mass buffer. Each thread
reads one speed and replaces it with the squared slowness in field
precision. Reject nonpositive or nonfinite input, overflowing squares,
nonnormal mass and an unrepresentable damped denominator. For the
same physical and rounded-coefficient stability limits as on the CPU,
let \(a=\sqrt{h_x^{-2}+h_z^{-2}}\) and use hats for coefficients rounded
to the field precision. Require both inequalities at every point

\[
v_i k a < L,\qquad
\frac{\sqrt{\widehat{k^2}}}{\sqrt{m_i}}
\sqrt{\widehat{h_x^{-2}}+\widehat{h_z^{-2}}}< L,\qquad
L=\begin{cases}1 & q=2\\\sqrt{3/4}& q=4.\end{cases}
\]

The largest left sides occur at the largest velocity and smallest
stored mass respectively. A failed comparison sets one atomic flag,
so no floating-point reduction or altered summation order is needed.
Reading back the flag before resizing outputs rejects invalid models
and allows the input to alias a previous result. A second flag check
at the end covers updates, source sums and receiver interpolation,
including nonfinite values away from receivers. Flags remain set until
checked. The CPU and GPU check the same conditions in double precision.

The [measurements](performance.md) favoured 32 × 8 cached blocks with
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

## Ownership and transfers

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

Let \(N=n_x n_z\), \(G\) be gather count, \(S,R\) the numbers of sources
and receivers, \(F\) the saved frame count and \(b\) the scalar width.
One complete-shot workspace requests the following payload in bytes
on this 64-bit host, excluding CUDA context, allocator overhead and
optional diagnostic padding.

\[
 b(4N+n_t+Gn_tR+FN)+(S+R)(32+4b)+4 .
\]

The four planes are mass, damping and two time levels. Other buffers hold
the wavelet, receiver traces, optional snapshots, four index/weight pairs
per point and the error flag. The final field reuses the current plane.
Damping, source/receiver tables and wavelet transfer at construction.
The optimised shot solver releases its host damping plane after upload.
The baseline keeps damping and a mass staging plane on the host.

At 2048² with 48 updates, one source, ten receivers and no saved frames
the request is **67,111,596 bytes** in FP32 and **134,222,836** in FP64.
Saving the 13 frames adds 208 MiB or 416 MiB. Each run uploads one
\(bN\) plane and downloads \(bGn_tR\) trace bytes, four flag bytes at
completion and four more during optimised validation. Saving fields
adds \(b(F+1)N\) bytes of output. There are no intermediate wave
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
Use the local toolkit wheel and Python setup from the [build guide](README.md).

```bash
python - <<'PY'
from ctypes import CDLL, byref, c_size_t
from os import environ
import numpy as np
from wavesleuth_native import Forward32, Forward64

runtime = CDLL(environ["CUDA_HOME"] + "/lib/libcudart.so.13")
def free():
    f, total = c_size_t(), c_size_t()
    assert runtime.cudaMemGetInfo(byref(f), byref(total)) == 0
    return f.value

for solver, dtype in [(Forward32, np.float32), (Forward64, np.float64)]:
    v = np.ones((2048, 2048), dtype)
    for save in (False, True):
        start = free()
        s = solver(shape=v.shape, extent=(2047., 2047.), nt=50, dt=.25,
                   space_order=4, frequency=.1875, sources=[(1., 1.)],
                   receivers=[(1., 1.)]*10, save_wavefield=save, execution="cuda")
        samples = [free()]
        for _ in range(3):
            s.propagate(v)
            samples.append(free())
        del s
        print(dtype, save, [(start - value) / 2**20 for value in [*samples, free()]])
PY
```
