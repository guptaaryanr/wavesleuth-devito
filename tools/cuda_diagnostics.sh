#!/usr/bin/env bash
# Run from the repository root. Pass toolkit-specific CMake options as arguments.
set -euo pipefail
unset WAVESLEUTH_CUDA_TEST_FAULT
dir=build/phase3/diagnostic
cmake -S . -B "$dir" "$@" -DCMAKE_BUILD_TYPE=Release \
    -DWAVESLEUTH_ENABLE_CUDA=ON -DWAVESLEUTH_CUDA_GUARDS=ON \
    -DWAVESLEUTH_ENABLE_OPENMP=OFF -DWAVESLEUTH_CUDA_FMA=OFF \
    -DWAVESLEUTH_BUILD_APPS=OFF -DBUILD_TESTING=ON
cmake --build "$dir" --parallel 3 --target wavesleuth_test_cuda
suite="$dir/native/wavesleuth_test_cuda"
"$suite" --quick

expect_fault() {
    local output status=0
    output=$(WAVESLEUTH_CUDA_TEST_FAULT="$1" "$suite" --quick 2>&1) || status=$?
    if [[ $status != "$2" || $output != *"$3"* ]]; then
        printf 'Unexpected outcome for %s (exit %s)\n%s\n' "$1" "$status" "$output" >&2
        exit 1
    fi
    printf 'Detected %s (exit %s)\n' "$1" "$status"
}
expect_fault prefix 86 'CUDA guard failure. prefix overwritten'
expect_fault suffix 86 'CUDA guard failure. suffix overwritten'
expect_fault skip-clear 1 'CUDA verification failed. Nonfinite CUDA wavefield'
