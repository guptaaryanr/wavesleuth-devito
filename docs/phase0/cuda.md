# CUDA development check

On 2026-12-17 the WSL 2 host (Ubuntu 24.04.5, x86-64, G++ 13.3.0) could
compile and run native CUDA C++20. The Windows driver exposed one GeForce
RTX 4070 Laptop GPU through `/usr/lib/wsl/lib/libcuda.so.1`. `nvidia-smi`
reported KMD 610.88, CUDA UMD 13.3 and 8,188 MiB of VRAM. The initial
shell had no `nvcc`. The GPU drives the display, so check free memory
before sizing experiments and expect variable timings.

## Reproduce from the repository root

Use the existing Windows driver under WSL 2, as described in
[NVIDIA’s WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/index.html).
The [CUDA 13.3.1 packages](https://pypi.org/project/cuda-toolkit/13.3.1/)
install under the user’s home directory. This leaves the application
environment, system packages and shell startup files unchanged.

```bash
prefix="$HOME/.local/opt/wavesleuth-cuda-13.3"
uv pip install --target "$prefix" 'cuda-toolkit[nvcc,cccl]==13.3.1'
export CUDA_HOME="$prefix/nvidia/cu13"
export PATH="$CUDA_HOME/bin:$PATH"
nvcc --version
nvidia-smi --query-gpu=name,compute_cap,memory.total,memory.free --format=csv
mkdir -p build/phase0
nvcc -std=c++20 -arch=sm_89 -O2 -lineinfo tools/cuda_smoke.cu -o build/phase0/cuda_smoke
build/phase0/cuda_smoke
```

Use the device’s compute capability for `-arch` on another GPU. The local
build used NVCC 13.3.73 and CUDA runtime 13.3.29. One run printed

```text
NVIDIA GeForce RTX 4070 Laptop GPU, sm_89, 36 SMs, 7054/8187 MiB free
PASS: 65537 FP32 values, 262148 bytes each way
```

The probe reports memory via `cudaMemGetInfo`, copies indices to the GPU,
computes `2*i + 1` in place, synchronizes and checks every result on the
CPU. All values are exactly representable. The final block has only one
valid thread. With `CUDA_VISIBLE_DEVICES="" build/phase0/cuda_smoke`, the
probe exited nonzero at device selection as expected. This establishes
the compiler, runtime, kernel launch and copy path. Wave propagation
accuracy and GPU performance remain untested.

## Debugging limitation

The sanitizer wheel lacked `TreeLauncherSubreaper`. The matching Linux
x86-64 `cuda_sanitizer_api` archive from
[NVIDIA’s 13.3.1 manifest](https://developer.download.nvidia.com/compute/cuda/redist/redistrib_13.3.1.json)
passed its SHA-256 check and supplied the missing launcher. It was
extracted separately under `$prefix`. Running
`"$prefix/compute-sanitizer/compute-sanitizer" --tool memcheck --error-exitcode 1 build/phase0/cuda_smoke`
then failed to initialize the Windows WDDM debugger interface before
checking the kernel. No host settings were changed. Memory checking
remains unverified on this host.
