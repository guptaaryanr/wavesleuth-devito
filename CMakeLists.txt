cmake_minimum_required(VERSION 3.20)
project(wavesleuth VERSION 2.0.0 LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
option(WAVESLEUTH_BUILD_APPS "Build the standalone forward example" ON)
option(WAVESLEUTH_BUILD_BENCHMARKS "Build the MPI scaling benchmark with MPI enabled" OFF)
option(WAVESLEUTH_BUILD_PYTHON "Build the wavesleuth_native extension" OFF)
option(WAVESLEUTH_ENABLE_OPENMP "Compile and link with OpenMP" OFF)
option(WAVESLEUTH_ENABLE_MPI "Build native distributed solvers and ensemble execution" OFF)
option(WAVESLEUTH_RUNTIME_SCHEDULE "Use OMP_SCHEDULE for the OpenMP wave solver" OFF)
option(WAVESLEUTH_ENABLE_CUDA "Build native CUDA propagation" OFF)
option(WAVESLEUTH_CUDA_FMA "Allow contraction in CUDA kernels for rounding studies" OFF)
option(WAVESLEUTH_CUDA_GUARDS "Poison and guard CUDA allocations for diagnostics" OFF)
option(WAVESLEUTH_ENABLE_SANITIZERS "Instrument C++ with ASan and UBSan" OFF)

if(WAVESLEUTH_RUNTIME_SCHEDULE AND NOT WAVESLEUTH_ENABLE_OPENMP)
    message(FATAL_ERROR "WAVESLEUTH_RUNTIME_SCHEDULE requires WAVESLEUTH_ENABLE_OPENMP")
endif()

if(WAVESLEUTH_ENABLE_CUDA)
    enable_language(CUDA)
    # The Linux toolkit wheel has libcudart.so.<major> without the usual
    # development symlink. CMake 3.28 still looks for it for static builds.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        string(REGEX MATCH "^[0-9]+" cuda_major "${CMAKE_CUDA_COMPILER_VERSION}")
        find_library(CUDA_CUDART NAMES cudart libcudart.so.${cuda_major}
                     PATHS ${CMAKE_CUDA_HOST_IMPLICIT_LINK_DIRECTORIES} NO_DEFAULT_PATH)
    endif()
    find_package(CUDAToolkit REQUIRED)
endif()

add_subdirectory(native)
