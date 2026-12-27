cmake_minimum_required(VERSION 3.20)
project(simularity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# Strict IEEE-754 binary64. Never enable fast-math or flushed contractions.
# MSVC /fp:strict is the counterpart of GCC/Clang -fno-fast-math with
# contractions disabled; /fp:precise would still allow some reassociation.
if(MSVC)
    add_compile_options(/fp:strict /utf-8 /EHsc)
    add_compile_definitions(NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES)
    if(SKBUILD)
        # Keep the C++ runtime in the extension so wheel repair does not add
        # a top-level DLL directory. Use the same runtime for all targets.
        set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
    endif()
else()
    add_compile_options(-fno-fast-math -ffp-contract=off)
endif()

find_package(Threads REQUIRED)

add_library(simularity_core STATIC
    cpp/src/exact.cpp
    cpp/src/linalg.cpp
    cpp/src/geometry.cpp
    cpp/src/charts.cpp
    cpp/src/constants.cpp
    cpp/src/camera.cpp
    cpp/src/numeric.cpp
    cpp/src/dop853.cpp
    cpp/src/hamiltonian.cpp
    cpp/src/worldline.cpp
    cpp/src/classify.cpp
    cpp/src/polar.cpp
    cpp/src/tail.cpp
    cpp/src/trace.cpp
    cpp/src/batch.cpp
    cpp/src/disc.cpp
    cpp/src/disc_trace.cpp
    cpp/src/transfer_units.cpp
    cpp/src/synchrotron.cpp
    cpp/src/thermal_table.cpp
    cpp/src/gold2020.cpp
    cpp/src/riaf.cpp
    cpp/src/jet.cpp
    cpp/src/grmhd.cpp
    cpp/src/transfer.cpp
    cpp/src/sky.cpp
)
target_include_directories(simularity_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/cpp/include>
)
target_compile_features(simularity_core PUBLIC cxx_std_20)
target_link_libraries(simularity_core PUBLIC Threads::Threads)

option(SIMULARITY_BUILD_TESTS "Build the C++ unit tests" ON)
if(SIMULARITY_BUILD_TESTS)
    enable_testing()
    add_executable(simularity_core_tests cpp/tests/test_core.cpp)
    target_link_libraries(simularity_core_tests PRIVATE simularity_core)
    add_test(NAME simularity_core_tests COMMAND simularity_core_tests)

    add_executable(simularity_dop853_tests cpp/tests/test_dop853.cpp)
    target_link_libraries(simularity_dop853_tests PRIVATE simularity_core)
    add_test(NAME simularity_dop853_tests COMMAND simularity_dop853_tests)

    add_executable(simularity_trace_tests cpp/tests/test_trace.cpp)
    target_link_libraries(simularity_trace_tests PRIVATE simularity_core)
    add_test(NAME simularity_trace_tests COMMAND simularity_trace_tests)

    add_executable(simularity_batch_tests cpp/tests/test_batch.cpp)
    target_link_libraries(simularity_batch_tests PRIVATE simularity_core)
    add_test(NAME simularity_batch_tests COMMAND simularity_batch_tests)

    add_executable(simularity_disc_tests cpp/tests/test_disc.cpp)
    target_link_libraries(simularity_disc_tests PRIVATE simularity_core)
    add_test(NAME simularity_disc_tests COMMAND simularity_disc_tests)

    add_executable(simularity_transfer_tests cpp/tests/test_transfer.cpp)
    target_link_libraries(simularity_transfer_tests PRIVATE simularity_core)
    add_test(NAME simularity_transfer_tests COMMAND simularity_transfer_tests)

    add_executable(simularity_gold_velocity_tests cpp/tests/test_gold_velocity.cpp)
    target_link_libraries(simularity_gold_velocity_tests PRIVATE simularity_core)
    add_test(NAME simularity_gold_velocity_tests COMMAND simularity_gold_velocity_tests)

    add_executable(simularity_grmhd_tests cpp/tests/test_grmhd.cpp)
    target_link_libraries(simularity_grmhd_tests PRIVATE simularity_core)
    add_test(NAME simularity_grmhd_tests COMMAND simularity_grmhd_tests)

    add_executable(simularity_worldline_tests cpp/tests/test_worldline.cpp)
    target_link_libraries(simularity_worldline_tests PRIVATE simularity_core)
    add_test(NAME simularity_worldline_tests COMMAND simularity_worldline_tests)
    add_executable(simularity_sky_tests cpp/tests/test_sky.cpp)
    target_link_libraries(simularity_sky_tests PRIVATE simularity_core)
    add_test(NAME simularity_sky_tests COMMAND simularity_sky_tests)
endif()

option(SIMULARITY_BUILD_PYTHON "Build the pybind11 module simularity.ks._native" OFF)
if(SKBUILD)
    set(SIMULARITY_BUILD_PYTHON ON)
endif()

if(SIMULARITY_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_native MODULE cpp/bindings/native.cpp)
    target_link_libraries(_native PRIVATE simularity_core)
    if(MSVC)
        target_compile_options(_native PRIVATE /fp:strict)
    else()
        target_compile_options(_native PRIVATE -fno-fast-math -ffp-contract=off)
    endif()
    install(TARGETS _native LIBRARY DESTINATION simularity/ks RUNTIME DESTINATION simularity/ks)
endif()
