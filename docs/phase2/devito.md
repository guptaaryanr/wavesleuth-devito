# Equivalent forward calls through Python

The [comparison](../../benchmarks/compare_cpu.py) uses the same spacing,
velocity jump, receiver positions, pulse, damping, fourth-order stencil and
time convention as the [C++ scaling experiment](scaling.md). Both solvers
use float32, one simultaneous shot, no saved fields and the same
`ForwardTraceEngine.run` API. Timing includes model validation, data
exchange, a fresh result and metadata. Construction, JIT, warm-up,
output verification, destruction of the returned arrays and I/O are
excluded. Each process alternates first and second place over seven pairs.

Use optimised serial against Devito's C target, then OpenMP against
Devito's OpenMP target with matching thread counts. Check the generated
parallel directive and the dense and sparse thread arguments. Each
process first records a native trace with gradual underflow. The first
Devito call leaves gradual underflow disabled on this host, as in
[Phase 1](../phase1/comparison.md). Both paths then run with that
setting. The CPU team adopts the caller's environment at shot entry.
These timings answer a different question from the standalone sweep,
which retains gradual underflow throughout.

## Performance and accuracy

The [first run](devito.csv) supplies the times and errors. Ratios are
medians of **paired Devito time divided by native time**. Above one
favours native. A [second run](devito-confirm.csv) measures repeatability.
The error is relative $L^2$ over the complete trace array.

| Grid | Threads | Native ms | Devito ms | Ratio | Ratio on repeat | Relative trace error |
|---|---:|---:|---:|---:|---:|---:|
| 64² | 1 | 1.13 | 3.63 | 2.89 | 2.55 | 7.55e−7 |
| 320² | 1 | 16.77 | 12.96 | 0.74 | 0.68 | 7.61e−7 |
| 2048² | 1 | 323.51 | 294.32 | 0.92 | 0.90 | 6.71e−7 |
| 64² | 4 | 1.23 | 5.85 | 3.93 | 4.09 | 3.09e−6 |
| 320² | 4 | 5.48 | 12.26 | 2.12 | 1.19 | 1.17e−5 |
| 2048² | 4 | 143.65 | 127.75 | 0.94 | 0.95 | 9.42e−5 |
| 64² | 8 | 1.69 | 14.89 | 7.10 | 2.50 | 3.09e−6 |
| 320² | 8 | 13.48 | 16.14 | 1.13 | 1.05 | 1.17e−5 |
| 2048² | 8 | 202.99 | 118.12 | 0.57 | 0.60 | 9.42e−5 |

The native path was faster on 64². The generated Devito OpenMP operator
used three parallel regions per step here, covering the grid, sparse
source and sparse receivers. Native uses a single region per shot. For
2048², Devito had the lower median across all three team sizes. Its
generated kernel uses fast math and dynamic scheduling, while native
checks every updated value and uses strict arithmetic and static rows.
The trials do not isolate a single reason for the performance difference.
At four workers the second large-grid ratio's interquartile interval
[0.89, 1.03] includes parity. There is no universal speed advantage.

All nine configurations reproduced the same numerical discrepancies on
repeat. Native traces close to the source were identical before and
after Devito for these cases. The largest peak-scaled discrepancy against
Devito was 1.38e−4. Both norms satisfy the
[pre-existing limits](../phase1/criteria.md). The larger error with
Devito OpenMP increased with grid size, prompting the following check.

## Isolating receiver rounding

Use just one update and make the Ricker sample at index one exactly
one by setting $f=6$. Place four receivers on the source's four grid
corners. At speed 1.5 and $k=0.25$, the exact result is
$k^2(1.5)^2(3,3,1,1)/8$. All three implementations deposited these
four **field** values exactly. Optimised serial, native OpenMP and
Devito C sampled them exactly. With the default fast-math compiler
settings, Devito OpenMP returned maximum absolute **receiver** errors
of 2.01e−7, 1.61e−6 and 6.44e−6 as the side increased from 64 to
320 and 2048.

Devito 4.8.23 formed the receiver position by multiplying the offset
by a reciprocal spacing before taking the floor. An error in this
product grows with absolute grid index. Rebuilding with
`DEVITO_SAFE_MATH=1` restored exact sampling at all three sizes,
holding the physical field, team size and positions fixed.
The [recorded values](receiver.csv) support a compiler-sensitive
interpolation effect. This test does not attribute every multi-step
difference to sampling. The application leaves Devito's settings intact.

## Reproduce

Use the [combined build](README.md#build-and-run) and the Phase 0
Python environment with Devito 4.8.23. Each invocation starts in a
fresh process. Use a separate temporary JIT directory for each
compiler control.

```bash
set -eo pipefail
out=runs/phase2-repeat
mkdir -p "$out"
export OMP_DYNAMIC=false OMP_PLACES=threads OMP_PROC_BIND=spread
export OPENBLAS_NUM_THREADS=1 GOMP_SPINCOUNT=10000
unset OMP_WAIT_POLICY DEVITO_SAFE_MATH
for workers in 1 4 8; do
  export OMP_NUM_THREADS=$workers DEVITO_LANGUAGE=openmp
  if [ "$workers" = 1 ]; then export DEVITO_LANGUAGE=C; fi
  for side in 64 320 2048; do
    python benchmarks/compare_cpu.py "$side"
  done
done | awk 'NR==1 || $0 !~ /^n,/' > "$out/devito.csv"
export OMP_NUM_THREADS=4
for mode in C openmp; do
  for safe in 0 1; do
    DEVITO_LANGUAGE=$mode DEVITO_SAFE_MATH=$safe TMPDIR="$(mktemp -d "$PWD/$out/jit.XXXXXX")" \
      python benchmarks/compare_cpu.py --probe
  done
done | awk 'NR==1 || $0 !~ /^n,/' > "$out/receiver.csv"
unset DEVITO_LANGUAGE
```
