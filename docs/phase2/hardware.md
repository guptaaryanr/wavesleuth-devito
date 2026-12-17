# CPU and memory measurements

On 17 December 2026 this WSL 2 guest sustained **49.81 GB/s** of useful
FP32 triad traffic with 11 workers. Four workers already reached 47.44 GB/s.
At 22 workers the default OpenMP wait policy was particularly costly.
These are measurements of this machine under its current scheduling
and power settings. They are useful starting points for modelling a
stencil, with different limits for arrays that fit in cache.

## Windows host and Linux guest

Windows 11 Home reported a Core Ultra 9 185H with 16 cores and 22 logical
processors on the Balanced power plan. [Intel's specification](https://www.intel.com/content/www/us/en/products/sku/236849/intel-core-ultra-9-processor-185h-24m-cache-up-to-5-10-ghz/specifications.html)
gives the core types and frequency ranges. The cache sizes below come
from the [Windows topology records](windows-topology.txt) returned by
[`GetLogicalProcessorInformationEx`](https://learn.microsoft.com/en-us/windows/win32/api/sysinfoapi/nf-sysinfoapi-getlogicalprocessorinformationex).

| Host core type | Cores × threads | Base / max turbo GHz | L1 data / instructions per core | Unified L2 |
|---|---:|---:|---:|---|
| Performance | 6 × 2 | 2.3 / 5.1 | 48 / 64 KiB | 2 MiB per core |
| Efficient | 8 × 1 | 1.8 / 3.8 | 32 / 64 KiB | 2 MiB per four cores |
| Low-power efficient | 2 × 1 | 1.0 / 2.5 | 32 / 64 KiB | 2 MiB for the pair |

The Windows masks show six SMT pairs and ten single-thread cores, nine
2 MiB L2 caches and a 24 MiB L3 shared by logical processors 0–19. The
last two processors share an L2 outside that L3 mask. Cache lines are
64 bytes. The host numbering has no established mapping to guest IDs.

Windows `Get-CimInstance Win32_PhysicalMemory` reported eight 2 GiB
devices, each 16 bits wide, split evenly across two controllers.
SMBIOS type 35 denotes [LPDDR5](https://www.dmtf.org/sites/default/files/standards/documents/DSP0134_3.8.0.pdf#page=104).
At the configured 7,467 MT/s, an ideal transfer over all eight paths
would give `7,467 × 10⁶ × 8 × 2 = 119.472 GB/s`. This assumes every
transfer carries useful data. The CPU shares memory with the host.

Ubuntu 24.04.5 on kernel `6.18.58.1-microsoft-standard-WSL2` reported
7.47 GiB RAM, one NUMA node, CPUs 0–21 allowed and no further cgroup
CPU or memory cap. `lscpu -e` grouped the virtual processors in 11
adjacent pairs. Linux sysfs described a 48 KiB L1d, 64 KiB L1i and
2 MiB L2 per pair, plus one 24 MiB L3 across all 22. In particular,
the guest's 22 MiB aggregate L2 overstates the host's 18 MiB.
Binding workers controls guest placement only.

The guest reported 3,071.999 MHz and Windows CIM sampled 2,300 MHz.
Neither establishes sustained per-core frequency. No CPU frequency
driver, thermal zones or CPU performance monitoring unit were visible
in the guest. A user-mode CPU-cycle request via `perf_event_open`
returned `ENOENT`. Wall time includes preemption, host contention and
any clock or thermal variation. There are no measured DRAM byte counts.

## Expected limits

* AVX2 and FMA are visible, with eight float or four double lanes per
  256-bit vector. AVX-512 is absent. GCC 13.3 selected `alderlake`
  for `-march=native`, defined `_OPENMP=201511` with `-fopenmp` and
  linked GNU libgomp 14.2. The build disables implicit FMA contraction.
* For ideal register-only FP32 arithmetic, [Meteor Lake instruction
  measurements](https://uops.info/html-instr/VFMADD132PS_YMM_YMM_YMM.html)
  give two independent packed FMAs per cycle on a P-core and one on
  an E-core. Assume one on each low-power core too. Counting 16 FLOP
  per instruction gives 704 GFLOP/s at the listed base clocks and
  `16 × (6 × 2 × 5.1 + 8 × 3.8 + 2 × 2.5) = 1,545.6 GFLOP/s` at
  the sum of individual turbo maxima. The latter is an optimistic
  estimate. Power limits and simultaneous load constrain actual clocks.
  SMT does not double a core's arithmetic units.
* A fourth-order axial stencil can reuse five neighbouring rows of
  its current field. At 2,048 columns these rows alone occupy 40 KiB
  in FP32, exceeding an E-core's L1d before loading other fields.
  Expect contiguous inner loops to help SIMD, and test blocking where
  reuse may spill out of L1. Expect large grids to saturate memory
  before all workers are busy. On small grids even a single barrier
  can consume much of a step.

## Measurements

The [raw CSV](hardware.csv) preserves nine timed trials per configuration
after one warm-up trial in a fresh process. Entries below give medians
and the middle 50% of trials in brackets, using the third and seventh
sorted observations. The first eight rows use spread binding with the
runtime's default spin count. The final three change only the spin
count to 1,000. Times use `omp_get_wtime`.

| Workers | Spin | Useful GB/s | FP32 GFLOP/s | μs per barrier |
|---:|---|---:|---:|---:|
| 1 | default | 16.69 [16.16, 18.78] | 69.79 [66.51, 70.62] | 0.16 [0.16, 0.16] |
| 2 | default | 24.99 [23.61, 26.08] | 107.01 [105.45, 113.06] | 0.26 [0.23, 0.28] |
| 4 | default | 47.44 [43.97, 48.73] | 247.91 [222.86, 280.20] | 0.49 [0.47, 0.51] |
| 6 | default | 38.14 [37.57, 38.88] | 215.22 [196.20, 227.15] | 0.86 [0.81, 1.00] |
| 8 | default | 43.11 [42.47, 45.23] | 221.30 [211.56, 237.67] | 0.90 [0.87, 0.94] |
| 11 | default | 49.81 [48.09, 52.05] | 313.73 [299.62, 317.14] | 0.93 [0.91, 1.05] |
| 16 | default | 41.37 [39.04, 43.38] | 393.83 [326.87, 417.09] | 3.09 [2.62, 7.25] |
| 22 | default | 9.40 [8.33, 10.50] | 180.21 [167.30, 195.13] | 9,937.75 [9,180.15, 11,185.48] |
| 8 | 1,000 | 45.12 [44.27, 46.10] | 285.57 [279.79, 320.24] | 20.44 [16.23, 38.06] |
| 16 | 1,000 | 45.78 [43.97, 48.85] | 433.93 [399.41, 449.88] | 289.21 [262.11, 295.48] |
| 22 | 1,000 | 44.29 [44.00, 44.56] | 458.37 [434.20, 475.80] | 441.54 [418.94, 597.19] |

**Bandwidth.** Parallel static first touch initialises three 64 MiB
arrays. Each timing includes a parallel region with three full passes
of `a = b + 3c` and a barrier per pass. Counting two reads and a write
gives 12 useful bytes per element. Disassembly shows packed multiply,
add and ordinary `vmovups` stores. Allowing another 4 bytes for fetching
each destination line before replacement gives an estimated 16 bytes.
The 11-worker median then corresponds to 66.41 GB/s of modelled traffic.
Use matching byte conventions on both sides of a roofline calculation.

**Arithmetic.** Each worker performs 2²² iterations of eight independent
FP32 vector FMAs. Disassembly confirms eight register-only
`vfmadd132ps` instructions in the loop. This timing includes team
entry, one CPU sample per worker, checksum reduction and exit. Equal
work per worker leaves the team waiting for its slowest member. Treat
the result as a workload-specific throughput measurement.

**Scheduling.** With eight workers, close placement gave 38.87 GB/s,
spread gave 43.11 and unbound gave 43.08. At two workers close beat
spread, 28.00 versus 24.99. Each worker's sampled guest CPU stayed
constant across all nine trials even in the two unbound runs. These
samples cannot detect migrations between observations. Placement,
asymmetric cores and changing load can all affect scaling.

Each barrier timing divides a parallel region containing 2,048 empty
barriers by that count, amortising team entry and exit. At 22 workers
even the preliminary run exceeded 40 seconds, so both full-team cases
use 64 barriers per trial. The large improvement at 22 workers with a
lower [libgomp spin count](https://gcc.gnu.org/onlinedocs/libgomp/GOMP_005fSPINCOUNT.html)
implicates waiting policy and scheduling when every vCPU is occupied.
Shorter spinning also raises the barrier cost at 8 and 16 workers.
The 22-worker result alone cannot justify a universal spin limit.

## Reproduce on Linux x86-64 with AVX2 and FMA

Check the guest with `lscpu -e`, `numactl --hardware`, `/proc/cpuinfo`
and `/sys/devices/system/cpu/cpu*/cache/index*/`. On the Windows host
these read-only PowerShell queries report the processor and memory.

```powershell
Get-CimInstance Win32_Processor |
    Select-Object Name,NumberOfCores,NumberOfLogicalProcessors,CurrentClockSpeed,L2CacheSize,L3CacheSize
Get-CimInstance Win32_PhysicalMemory |
    Select-Object DeviceLocator,Capacity,SMBIOSMemoryType,ConfiguredClockSpeed,DataWidth
powercfg.exe /getactivescheme
```

Use a quiet machine and the same placement settings. The
[standalone probe](../../benchmarks/machine.cpp) needs no solver build.

```bash
set -eo pipefail
dir=build/phase2/host
mkdir -p "$dir" runs/phase2/host
g++ -std=c++20 -O3 -DNDEBUG -march=native -mprefer-vector-width=256 \
    -ffp-contract=off -fopenmp -Wall -Wextra -Wpedantic benchmarks/machine.cpp -o "$dir/machine"
objdump -Cd -Mintel "$dir/machine" > "$dir/disasm.txt"
export OMP_DYNAMIC=false OMP_PLACES=threads
unset OMP_WAIT_POLICY GOMP_SPINCOUNT
probe_teams() {
    local binding=$1
    shift
    for p in "$@"
    do
        OMP_PROC_BIND=$binding OMP_NUM_THREADS=$p "$dir/machine" |
            awk -v b="$binding" -v s="${GOMP_SPINCOUNT:-default}" 'NR>1 {print b "," s "," $0}'
    done
}
{
    echo 'binding,spin,threads,trial,triad_ms,GB_s,fma_ms,GFLOP_s,barriers,barrier_us,guest_cpus'
    probe_teams spread 1 2 4 6 8 11 16 22
    probe_teams close 2 8
    probe_teams false 2 8
    GOMP_SPINCOUNT=1000 probe_teams spread 8 16 22
} > runs/phase2/host/probes.csv
```
