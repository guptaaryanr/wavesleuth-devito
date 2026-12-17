set(CMAKE_CXX_EXTENSIONS OFF)

function(wavesleuth_cxx_options target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive-)
    elseif(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(WAVESLEUTH_ENABLE_SANITIZERS)
        if(MSVC OR NOT CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
            message(FATAL_ERROR "Combined ASan and UBSan require GCC or Clang")
        endif()
        target_compile_options(${target} PRIVATE
            -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=all)
    endif()
endfunction()

add_library(wavesleuth STATIC src/material.cpp src/acoustic.cpp)
add_library(wavesleuth::wavesleuth ALIAS wavesleuth)
target_compile_features(wavesleuth PUBLIC cxx_std_20)
target_include_directories(wavesleuth PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>")
set_target_properties(wavesleuth PROPERTIES POSITION_INDEPENDENT_CODE ON)
wavesleuth_cxx_options(wavesleuth)

if(WAVESLEUTH_ENABLE_SANITIZERS)
    # Executables consuming the instrumented archive need the sanitizer runtimes.
    target_link_options(wavesleuth INTERFACE -fsanitize=address,undefined)
endif()
if(WAVESLEUTH_ENABLE_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_link_libraries(wavesleuth PUBLIC OpenMP::OpenMP_CXX)
endif()

if(WAVESLEUTH_BUILD_APPS)
    add_executable(wavesleuth_demo apps/demo.cpp)
    target_link_libraries(wavesleuth_demo PRIVATE wavesleuth::wavesleuth)
    wavesleuth_cxx_options(wavesleuth_demo)
    install(TARGETS wavesleuth_demo RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    add_executable(wavesleuth_forward apps/forward.cpp)
    target_link_libraries(wavesleuth_forward PRIVATE wavesleuth::wavesleuth)
    wavesleuth_cxx_options(wavesleuth_forward)
    install(TARGETS wavesleuth_forward RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
endif()

if(WAVESLEUTH_BUILD_BENCHMARKS)
    add_executable(wavesleuth_bench ../benchmarks/serial.cpp)
    target_link_libraries(wavesleuth_bench PRIVATE wavesleuth::wavesleuth)
    wavesleuth_cxx_options(wavesleuth_bench)
endif()

if(BUILD_TESTING)
    add_executable(wavesleuth_tests tests/test_material.cpp)
    target_link_libraries(wavesleuth_tests PRIVATE wavesleuth::wavesleuth)
    wavesleuth_cxx_options(wavesleuth_tests)
    add_test(NAME wavesleuth_material COMMAND wavesleuth_tests)
    foreach(test IN ITEMS acoustic modes pulses)
        add_executable(wavesleuth_${test} tests/test_${test}.cpp)
        target_link_libraries(wavesleuth_${test} PRIVATE wavesleuth::wavesleuth)
        wavesleuth_cxx_options(wavesleuth_${test})
        add_test(NAME wavesleuth_${test} COMMAND wavesleuth_${test})
    endforeach()
endif()

if(WAVESLEUTH_ENABLE_CUDA)
    add_executable(wavesleuth_cuda_smoke ../tools/cuda_smoke.cu)
    set_target_properties(wavesleuth_cuda_smoke PROPERTIES
        CUDA_STANDARD 20 CUDA_STANDARD_REQUIRED ON CUDA_EXTENSIONS OFF)
endif()

if(WAVESLEUTH_BUILD_PYTHON)
    find_package(Python 3.10 REQUIRED COMPONENTS Interpreter Development.Module)
    # A wheel installs its CMake config under the selected interpreter's site-packages.
    execute_process(COMMAND "${Python_EXECUTABLE}" -m pybind11 --cmakedir
        OUTPUT_VARIABLE pybind11_hint OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    find_package(pybind11 2.13 CONFIG REQUIRED HINTS "${pybind11_hint}")
    pybind11_add_module(wavesleuth_native NO_EXTRAS bindings/python.cpp)
    target_link_libraries(wavesleuth_native PRIVATE wavesleuth::wavesleuth)
    wavesleuth_cxx_options(wavesleuth_native)
    install(TARGETS wavesleuth_native LIBRARY DESTINATION . COMPONENT python EXCLUDE_FROM_ALL)
endif()

include(CMakePackageConfigHelpers)
set(package_dir "${CMAKE_INSTALL_LIBDIR}/cmake/wavesleuth")
configure_package_config_file(cmake/wavesleuthConfig.cmake.in
    "${CMAKE_CURRENT_BINARY_DIR}/wavesleuthConfig.cmake"
    INSTALL_DESTINATION "${package_dir}")
install(TARGETS wavesleuth EXPORT wavesleuthTargets ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}")
install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}")
install(EXPORT wavesleuthTargets NAMESPACE wavesleuth:: DESTINATION "${package_dir}")
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/wavesleuthConfig.cmake" DESTINATION "${package_dir}")
