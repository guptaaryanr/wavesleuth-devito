set(CMAKE_CXX_EXTENSIONS OFF)

function(wavesleuth_cxx_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:/W4;/permissive->")
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
    endif()
    if(WAVESLEUTH_ENABLE_SANITIZERS)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "Combined ASan and UBSan require GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fsanitize=address,undefined;-fno-omit-frame-pointer;-fno-sanitize-recover=all>")
    endif()
endfunction()

add_library(wavesleuth STATIC src/material.cpp src/acoustic.cpp src/adjoint.cpp src/cpu.cpp
    src/batch.cpp src/batch_cpu.cpp src/krylov.cpp src/diffusion.cpp src/change.cpp)
add_library(wavesleuth::wavesleuth ALIAS wavesleuth)
target_compile_features(wavesleuth PUBLIC cxx_std_20)
target_include_directories(wavesleuth PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set_target_properties(wavesleuth PROPERTIES POSITION_INDEPENDENT_CODE ON)
wavesleuth_cxx_options(wavesleuth)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    # Keep operation boundaries identical in scalar tails and SIMD lanes.
    target_compile_options(wavesleuth PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-ffp-contract=off>")
endif()

if(WAVESLEUTH_ENABLE_SANITIZERS)
    # Executables consuming the instrumented archive need the sanitizer runtimes.
    target_link_options(wavesleuth INTERFACE -fsanitize=address,undefined)
endif()
if(WAVESLEUTH_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(wavesleuth PUBLIC OpenMP::OpenMP_CXX)
    if(WAVESLEUTH_RUNTIME_SCHEDULE)
        target_compile_definitions(wavesleuth PRIVATE WAVESLEUTH_RUNTIME_SCHEDULE)
    endif()
endif()

function(wavesleuth_executable target source library)
    add_executable(${target} ${source})
    target_link_libraries(${target} PRIVATE ${library})
    wavesleuth_cxx_options(${target})
endfunction()

if(WAVESLEUTH_BUILD_APPS)
    wavesleuth_executable(wavesleuth_forward apps/forward.cpp wavesleuth::wavesleuth)
    install(TARGETS wavesleuth_forward RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()

if(BUILD_TESTING)
    foreach(test IN ITEMS material acoustic modes pulses cpu batch adjoint krylov regularisation)
        wavesleuth_executable(wavesleuth_${test} tests/test_${test}.cpp wavesleuth::wavesleuth)
        add_test(NAME wavesleuth_${test} COMMAND wavesleuth_${test})
    endforeach()
    set_tests_properties(wavesleuth_cpu wavesleuth_batch wavesleuth_adjoint wavesleuth_krylov PROPERTIES
        ENVIRONMENT "OMP_DYNAMIC=FALSE;OMP_WAIT_POLICY=PASSIVE")
endif()

if(WAVESLEUTH_ENABLE_CUDA)
    target_sources(wavesleuth PRIVATE src/cuda.cu src/diffusion_cuda.cu)
    target_compile_definitions(wavesleuth PRIVATE WAVESLEUTH_CUDA)
    if(WAVESLEUTH_CUDA_GUARDS)
        target_compile_definitions(wavesleuth PRIVATE WAVESLEUTH_CUDA_GUARDS)
    endif()
    target_link_libraries(wavesleuth PRIVATE CUDA::cudart_static)
    if(CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        target_compile_options(wavesleuth PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-lineinfo;--fmad=$<IF:$<BOOL:${WAVESLEUTH_CUDA_FMA}>,true,false>>")
    elseif(NOT WAVESLEUTH_CUDA_FMA)
        target_compile_options(wavesleuth PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-ffp-contract=off>")
    endif()
    set_target_properties(wavesleuth PROPERTIES
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
    if(BUILD_TESTING)
        wavesleuth_executable(wavesleuth_test_cuda tests/test_cuda.cpp wavesleuth::wavesleuth)
        add_test(NAME wavesleuth_cuda COMMAND wavesleuth_test_cuda)
        add_test(NAME wavesleuth_batch_cuda COMMAND wavesleuth_batch cuda)
        add_test(NAME wavesleuth_adjoint_cuda COMMAND wavesleuth_adjoint cuda)
        wavesleuth_executable(wavesleuth_diffusion_cuda tests/test_diffusion_cuda.cpp wavesleuth::wavesleuth)
        add_test(NAME wavesleuth_diffusion_cuda COMMAND wavesleuth_diffusion_cuda)
        set_tests_properties(wavesleuth_batch_cuda wavesleuth_adjoint_cuda wavesleuth_diffusion_cuda
            PROPERTIES SKIP_RETURN_CODE 77)
        set_tests_properties(wavesleuth_cuda PROPERTIES SKIP_RETURN_CODE 77
            ENVIRONMENT "OMP_NUM_THREADS=4;OMP_DYNAMIC=FALSE;OMP_WAIT_POLICY=PASSIVE")
        foreach(test IN ITEMS modes pulses)
            foreach(mode IN ITEMS cuda-baseline cuda)
                add_test(NAME wavesleuth_${test}_${mode} COMMAND wavesleuth_${test} ${mode})
                set_tests_properties(wavesleuth_${test}_${mode} PROPERTIES SKIP_RETURN_CODE 77)
            endforeach()
        endforeach()
    endif()
endif()

if(WAVESLEUTH_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    # A wheel installs its CMake config under the selected interpreter's site-packages.
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_hint OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    find_package(pybind11 2.13 CONFIG REQUIRED HINTS "${pybind11_hint}")
    pybind11_add_module(wavesleuth_native NO_EXTRAS bindings/python.cpp bindings/krylov.cpp
        bindings/diffusion.cpp)
    target_link_libraries(wavesleuth_native PRIVATE wavesleuth::wavesleuth)
    wavesleuth_cxx_options(wavesleuth_native)
    install(TARGETS wavesleuth_native LIBRARY DESTINATION . COMPONENT python EXCLUDE_FROM_ALL)
endif()

if(WAVESLEUTH_ENABLE_MPI)
    set(MPI_CXX_SKIP_MPICXX ON)
    find_package(MPI REQUIRED COMPONENTS CXX)
    add_library(wavesleuth_mpi STATIC src/common.cpp src/ensemble.cpp src/shots.cpp src/spatial.cpp)
    add_library(wavesleuth::mpi ALIAS wavesleuth_mpi)
    set_target_properties(wavesleuth_mpi PROPERTIES EXPORT_NAME mpi POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(wavesleuth_mpi PUBLIC wavesleuth::wavesleuth MPI::MPI_CXX)
    wavesleuth_cxx_options(wavesleuth_mpi)
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(wavesleuth_mpi PRIVATE -ffp-contract=off)
    endif()
    install(TARGETS wavesleuth_mpi EXPORT wavesleuthTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
    if(WAVESLEUTH_BUILD_BENCHMARKS)
        wavesleuth_executable(wavesleuth_mpi_bench ../benchmarks/mpi/scaling.cpp wavesleuth::mpi)
    endif()
    if(WAVESLEUTH_BUILD_PYTHON)
        pybind11_add_module(wavesleuth_mpi_python NO_EXTRAS bindings/mpi.cpp)
        set_target_properties(wavesleuth_mpi_python PROPERTIES OUTPUT_NAME wavesleuth_mpi)
        target_link_libraries(wavesleuth_mpi_python PRIVATE wavesleuth::mpi)
        wavesleuth_cxx_options(wavesleuth_mpi_python)
        install(TARGETS wavesleuth_mpi_python LIBRARY DESTINATION . COMPONENT python EXCLUDE_FROM_ALL)
        if(BUILD_TESTING)
            add_test(NAME mpi_python COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 3
                ${MPIEXEC_PREFLAGS} "${Python_EXECUTABLE}" ${MPIEXEC_POSTFLAGS}
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/ensemble_binding.py")
            set_tests_properties(mpi_python PROPERTIES TIMEOUT 45 PROCESSORS 3
                ENVIRONMENT "PYTHONPATH=$<TARGET_FILE_DIR:wavesleuth_mpi_python>;OPENBLAS_NUM_THREADS=1")
        endif()
    endif()
    if(BUILD_TESTING)
        foreach(test IN ITEMS ensemble shots spatial)
            wavesleuth_executable(wavesleuth_${test} tests/test_${test}.cpp wavesleuth::mpi)
            set(team_sizes 1 2 3 5)
            if(test STREQUAL "spatial")
                list(APPEND team_sizes 7)
            endif()
            foreach(ranks IN LISTS team_sizes)
                add_test(NAME mpi_${test}_${ranks}
                    COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} ${ranks}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:wavesleuth_${test}> ${MPIEXEC_POSTFLAGS})
                set_tests_properties(mpi_${test}_${ranks} PROPERTIES TIMEOUT 90 PROCESSORS ${ranks}
                    ENVIRONMENT "OMP_DYNAMIC=FALSE;OMP_WAIT_POLICY=PASSIVE;OMP_NUM_THREADS=2")
            endforeach()
        endforeach()
        if(WAVESLEUTH_ENABLE_CUDA)
            add_test(NAME mpi_shots_cuda COMMAND "${MPIEXEC_EXECUTABLE}" ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:wavesleuth_shots> ${MPIEXEC_POSTFLAGS} cuda)
            set_tests_properties(mpi_shots_cuda PROPERTIES TIMEOUT 90 PROCESSORS 2 SKIP_RETURN_CODE 77
                ENVIRONMENT "OMP_NUM_THREADS=1")
        endif()
    endif()
endif()

include(CMakePackageConfigHelpers)
set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/wavesleuth")
configure_package_config_file(cmake/wavesleuthConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/wavesleuthConfig.cmake"
    INSTALL_DESTINATION "${package_dir}")
install(TARGETS wavesleuth EXPORT wavesleuthTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}" PATTERN "mpi" EXCLUDE)
if(WAVESLEUTH_ENABLE_MPI)
    install(DIRECTORY include/wavesleuth/mpi DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/wavesleuth")
endif()
install(EXPORT wavesleuthTargets NAMESPACE wavesleuth:: DESTINATION "${package_dir}")
write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/wavesleuthConfigVersion.cmake"
    VERSION "${PROJECT_VERSION}" COMPATIBILITY SameMajorVersion)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/wavesleuthConfig.cmake"
              "${CMAKE_CURRENT_BINARY_DIR}/wavesleuthConfigVersion.cmake" DESTINATION "${package_dir}")
