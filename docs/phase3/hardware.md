# Local CUDA environment and performance limits

On 17 December 2026 the [standalone probe](../../benchmarks/gpu_machine.cu)
measured **204.06 GB/s** for a streaming triad and **18.89 TFLOP/s**
for FP32 fused multiply-add on the local RTX 4070 Laptop GPU. The
corresponding FP64 arithmetic rate was **301.24 GFLOP/s**. These rates
describe a calibration workload, independent of the acoustic solver.

## Machine

The [WSL 2 host](../phase2/hardware.md) used Ubuntu 24.04.5, Windows
WDDM driver 610.88, CUDA driver API 13.3, CUDA runtime 13.3.29,
NVCC 13.3.73 and G++ 13.3. CUDA device 0 and `nvidia-smi -q` reported
the following configuration.

| Resource | Observed or architectural limit |
|---|---|
| Ada Lovelace, compute capability 8.9 | 36 streaming multiprocessors (SMs), 128 CUDA cores each |
| Execution | 32 threads per warp, 1,024 threads per block, up to 1,536 threads or 48 warps and 24 blocks per SM |
| Registers | 65,536 32-bit registers per SM and per block, 255 per thread |
| Unified L1, texture and shared storage | 128 KiB per SM, up to 100 KiB shared, 48 KiB per block by default or 99 KiB dynamic with opt-in |
| L2 | 32 MiB shared across SMs |
| GDDR6 | 8 GiB installed, 8,187.5 MiB CUDA-visible, 7,054 MiB free at probe start |
| Host link | PCIe 4.0 ×8, one asynchronous copy engine reported |

The [Ada tuning guide](https://docs.nvidia.com/cuda/ada-tuning-guide/index.html)
explains the shared memory carveout. At 256 threads per block, thread
capacity alone allows six blocks per SM. Register allocation granularity
and shared memory can lower that bound. [NVIDIA's laptop specifications](https://www.nvidia.com/en-us/geforce/laptops/compare/)
confirm 4,608 CUDA cores and a 128-bit memory bus. The reported memory
clock gives a nominal `8.001 GHz × 2 × 16 B = 256.03 GB/s`.

The [Ada architecture](https://images.nvidia.com/aem-dam/Solutions/Data-Center/l4/nvidia-ada-gpu-architecture-whitepaper-V2.02.pdf)
also supports FP16, BF16 and reduced-precision Tensor Core modes including
TF32 and FP8. The scalar CUDA tests use FP32 and FP64, with a reported
throughput ratio of 64 and a measured ratio of 62.7. The runtime's
1,605 MHz clock attribute did not track boost. SM clocks sampled before
and after the probe were 210 and 2,505 MHz, with temperatures of 55 and
58 °C. At 2,505 MHz the ideal FP32 FMA rate would be 23.09 TFLOP/s.
Clock and power settings were left unchanged.

## Calibration

The [raw timings](hardware.csv) include both CUDA events and elapsed
host time. Values below are medians of nine trials after three warm-ups.
Brackets give the third and seventh sorted rates. For transfers, wall
time runs from before the start event through completion of the stop
event, including any host staging. For device kernels the rate uses
elapsed event time. A single stream serializes the operations.

| Operation | Median ms | Rate [middle 50%] |
|---|---:|---:|
| Pageable host → device | 15.181 | 8.84 [7.58, 9.17] GB/s |
| Pageable device → host | 14.376 | 9.34 [9.01, 10.02] GB/s |
| Pinned host → device | 11.223 | 11.96 [11.96, 12.00] GB/s |
| Pinned device → host | 10.882 | 12.33 [12.20, 12.52] GB/s |
| Device copy kernel | 1.363 | 196.88 [195.35, 211.60] GB/s |
| Device triad kernel | 1.973 | 204.06 [199.50, 219.80] GB/s |
| FP32 FMA | 4.093 | 18,888.53 [17,797.61, 18,893.26] GFLOP/s |
| FP64 FMA | 4.010 | 301.24 [283.91, 301.62] GFLOP/s |

Each array spans 128 MiB. The device copy counts 8 useful bytes per
element and the triad `c = a + 3b` counts 12. These rates estimate
streaming bandwidth from logical traffic. The arithmetic probe launches
576 blocks of 256 threads. Each thread runs eight independent FMA
chains for 32,768 FP32 or 512 FP64 iterations, counting two FLOP per
FMA. Disassembly confirmed 32 FFMA or DFMA instructions per four
unrolled iterations. PTXAS reported no spills. The final triad is
checked elementwise and the arithmetic outputs for finite positive values.

Using the triad and FMA medians as empirical roofline limits places the
balance points at 92.6 FP32 and 1.48 FP64 FLOP per byte. An array that
fits in L2 can exceed this streaming rate. Divisions, dependencies and
launch gaps can reduce achieved throughput. Even pinned transfers here
are about 17 times slower than the device triad per useful byte, a
reason to keep simulation state resident between steps.

## Reproduction and profiler access

Use the [Phase 0 compiler setup](../phase0/cuda.md) and run from the
repository root with the GPU otherwise idle.

```bash
mkdir -p build/phase3/host runs/phase3/host
nvcc -std=c++20 -O3 -arch=sm_89 -lineinfo -Xptxas=-v benchmarks/gpu_machine.cu \
    -o build/phase3/host/gpu_machine
nvidia-smi -q
build/phase3/host/gpu_machine > runs/phase3/host/hardware.csv
```

The tools used here came from [NVIDIA's Ubuntu 24.04 repository](https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/).
The packages were verified against the repository's SHA-256 entries
and unpacked locally with `dpkg-deb -x` under `build/phase3/tools`.
Versions were `nsight-systems-2026.1.3` (2026.1.3.425),
`nsight-compute-2026.2.1` (2026.2.1.5), `cuda-cuobjdump-13-3` and
`cuda-nvdisasm-13-3` (both 13.3.73).

```bash
tools="$PWD/build/phase3/tools"
export PATH="$tools/opt/nvidia/nsight-systems/2026.1.3/bin:$tools/opt/nvidia/nsight-compute/2026.2.1:$tools/usr/local/cuda-13.3/bin:$PATH"
cuobjdump -sass build/phase3/host/gpu_machine > build/phase3/host/sass.txt
nsys profile --sample=none --cpuctxsw=none --trace=cuda --force-overwrite=true \
    -o build/phase3/host/smoke build/phase0/cuda_smoke
nsys stats --report cuda_api_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum \
    --force-export=true build/phase3/host/smoke.nsys-rep
```

Nsight Systems traced the smoke kernel and both copies. Nsight Compute
with `--clock-control none --launch-count 1 --set basic` returned
`ERR_NVGPUCTRPERM`, also seen with launch metrics alone. Actual cache
transactions, bank conflicts and achieved occupancy remain unavailable
from counters. Compute Sanitizer 2026.2.1 again failed to initialise
the WDDM debugger interface before memcheck. Both tools exited with
status 1 even though the underlying smoke application passed.
