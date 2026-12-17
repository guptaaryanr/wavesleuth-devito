# CUDA allocation diagnostics

[Compute Sanitizer failed to initialise on this host](hardware.md).
The optional `WAVESLEUTH_CUDA_GUARDS` build checks the solver's device
buffers while running the [numerical tests](verification.md). Use a
separate build for timings. Guard checks add device synchronisation,
two host copies and 8 KiB per nonempty allocation.

## Reproduce

From the repository root with [the local CUDA toolkit](../phase0/cuda.md)
on `PATH`, run the following commands. Adjust the GPU architecture and
omit the explicit runtime path on toolkits with an unversioned library.

```bash
bash tools/cuda_diagnostics.sh -DCMAKE_CUDA_ARCHITECTURES=89 \
    -DCUDA_CUDART="$CUDA_HOME/lib/libcudart.so.13"
build/phase3/diagnostic/native/wavesleuth_test_cuda
```

The script builds Release with OpenMP and CUDA FMA contraction disabled,
runs `--quick`, then tests three deliberate faults in separate processes.
It requires both the expected status and message for each fault.
The second command exercises the full time histories.

## Observations on the RTX 4070 Laptop GPU

Both lengths passed for `cuda-baseline` and `cuda` in FP32 and FP64.
Each combination covered 42 forward cases against serial C++ as well
as near-CFL, overflow and recovery tests. No guard changed and no
unexpected nonfinite value reached the checked fields or traces.

| Injected fault | Observed result |
| --- | --- |
| Device store one byte before the payload | Prefix overwritten, exit 86 |
| Device store one byte after the payload | Suffix overwritten, exit 86 |
| Skip floating-point buffer clears | Nonfinite CUDA wavefield or acquisition on the first 5 × 5 case, exit 1 |

[The guard code](../../native/src/cuda_guards.cuh) fills fresh payloads
with `0xff` bytes, a NaN for both floating formats. It checks every byte
of the 4096-byte prefix (`0xa5`) and suffix (`0x5a`) before freeing each
allocation. The two deliberate stores stay within those padded allocations.
Only a guarded build reads `WAVESLEUTH_CUDA_TEST_FAULT`.

The checks can miss reads outside a buffer, writes beyond the padding,
in-buffer indexing errors and overwritten bytes restored before teardown.
Poison detects missing initialisation only when it affects a checked
result. Reused storage may contain finite values. Additional synchronisation
can hide ordering errors. Race, barrier and shared-memory errors still
require separate investigation.

The four Compute Sanitizer tools (`memcheck`, `initcheck`, `racecheck`
and `synccheck`) all failed to initialise the WDDM debugger when run
on `wavesleuth_test_cuda --quick`. The test process can still print
successful comparisons in this case. None counts as a clean sanitizer
run. To repeat on a supported host with the tools on `PATH`, use

```bash
set -e
for tool in memcheck initcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 \
        build/phase3/cuda/native/wavesleuth_test_cuda --quick
done
```

For ordering, the [kernel dependencies](method.md) give one writer per
field element and one writer per trace sample. The only shared flag
uses atomic exchange. [Numerical controls](verification.md) exercise
overlapping kicks, partial blocks, tile reuse and the block barrier
before sampling. Repeated calls on the same solver and on independent
streams reproduce the output arrays. These tests provide evidence for
the ordering argument. They cannot exclude every possible race.
