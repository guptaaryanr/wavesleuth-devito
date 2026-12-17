cmake_minimum_required(VERSION 3.20)
project(wavesleuth LANGUAGES CXX)

include(CTest)
include(GNUInstallDirs)
option(WAVESLEUTH_BUILD_APPS "Build the native demonstration" ON)
option(WAVESLEUTH_BUILD_BENCHMARKS "Build the serial acoustic benchmark" OFF)
option(WAVESLEUTH_BUILD_PYTHON "Build the wavesleuth_native extension" OFF)
option(WAVESLEUTH_ENABLE_OPENMP "Compile and link with OpenMP" OFF)
option(WAVESLEUTH_RUNTIME_SCHEDULE "Use OMP_SCHEDULE for the OpenMP wave solver" OFF)
option(WAVESLEUTH_ENABLE_CUDA "Build the standalone CUDA smoke check" OFF)
option(WAVESLEUTH_ENABLE_SANITIZERS "Instrument C++ with ASan and UBSan" OFF)

if(WAVESLEUTH_RUNTIME_SCHEDULE AND NOT WAVESLEUTH_ENABLE_OPENMP)
    message(FATAL_ERROR "WAVESLEUTH_RUNTIME_SCHEDULE requires WAVESLEUTH_ENABLE_OPENMP")
endif()

if(WAVESLEUTH_ENABLE_CUDA)
    enable_language(CUDA)
endif()

add_subdirectory(native)
