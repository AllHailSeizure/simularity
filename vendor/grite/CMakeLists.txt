cmake_minimum_required(VERSION 3.20)
project(GRITE VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

find_package(Threads REQUIRED)

add_library(simularity_core STATIC
    src/exact.cpp
    src/linalg.cpp
    src/geometry.cpp
    src/charts.cpp
    src/constants.cpp
    src/camera.cpp
    src/numeric.cpp
    src/dop853.cpp
    src/hamiltonian.cpp
    src/worldline.cpp
    src/classify.cpp
    src/polar.cpp
    src/tail.cpp
    src/trace.cpp
    src/batch.cpp
    src/disc.cpp
    src/disc_trace.cpp
    src/transfer_units.cpp
    src/synchrotron.cpp
    src/thermal_table.cpp
    src/gold2020.cpp
    src/riaf.cpp
    src/jet.cpp
    src/grmhd.cpp
    src/transfer.cpp
    src/polarized_transfer.cpp
    src/polarization_transport.cpp
    src/polarized_synchrotron.cpp
    src/polarized_imaging.cpp
    src/polarized_disc.cpp
    src/sky.cpp
)
add_library(GRITE::core ALIAS simularity_core)
set_target_properties(simularity_core PROPERTIES EXPORT_NAME core)
# Explicit source provenance: never infer from a parent checkout or a vendored tree.
set(GRITE_SOURCE_REVISION "unknown" CACHE STRING "Full GRITE source Git revision, or unknown")
string(LENGTH "${GRITE_SOURCE_REVISION}" _grite_revision_length)
if(NOT GRITE_SOURCE_REVISION STREQUAL "unknown" AND
   (NOT _grite_revision_length EQUAL 40 OR NOT GRITE_SOURCE_REVISION MATCHES "^[0-9a-f]+$"))
    message(FATAL_ERROR "GRITE_SOURCE_REVISION must be unknown or a full lowercase 40-digit Git SHA")
endif()
configure_file(cmake/version.hpp.in generated/grite/version.hpp @ONLY)
target_include_directories(simularity_core PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/generated>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(simularity_core PUBLIC cxx_std_20)
target_link_libraries(simularity_core PUBLIC Threads::Threads)

# Public inline numerical templates must use the same strict arithmetic as
# the compiled library. Downstream targets inherit these flags.
if(MSVC)
    target_compile_options(simularity_core PUBLIC /fp:strict /utf-8 /EHsc)
    target_compile_definitions(simularity_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _USE_MATH_DEFINES)
else()
    target_compile_options(simularity_core PUBLIC -fno-fast-math -ffp-contract=off)
endif()

option(GRITE_BUILD_TESTS "Build the C++ unit tests" ON)
if(GRITE_BUILD_TESTS)
    enable_testing()
    add_executable(simularity_core_tests tests/test_core.cpp)
    target_link_libraries(simularity_core_tests PRIVATE simularity_core)
    add_test(NAME simularity_core_tests COMMAND simularity_core_tests)

    add_executable(simularity_dop853_tests tests/test_dop853.cpp)
    target_link_libraries(simularity_dop853_tests PRIVATE simularity_core)
    add_test(NAME simularity_dop853_tests COMMAND simularity_dop853_tests)

    add_executable(simularity_trace_tests tests/test_trace.cpp)
    target_link_libraries(simularity_trace_tests PRIVATE simularity_core)
    add_test(NAME simularity_trace_tests COMMAND simularity_trace_tests)

    add_executable(simularity_batch_tests tests/test_batch.cpp)
    target_link_libraries(simularity_batch_tests PRIVATE simularity_core)
    add_test(NAME simularity_batch_tests COMMAND simularity_batch_tests)

    add_executable(simularity_disc_tests tests/test_disc.cpp)
    target_link_libraries(simularity_disc_tests PRIVATE simularity_core)
    add_test(NAME simularity_disc_tests COMMAND simularity_disc_tests)

    add_executable(grite_polarized_disc_tests tests/test_polarized_disc.cpp)
    target_link_libraries(grite_polarized_disc_tests PRIVATE simularity_core)
    add_test(NAME grite_polarized_disc_tests COMMAND grite_polarized_disc_tests)

    add_executable(grite_polarized_imaging_tests tests/test_polarized_imaging.cpp)
    target_link_libraries(grite_polarized_imaging_tests PRIVATE simularity_core)
    add_test(NAME grite_polarized_imaging_tests COMMAND grite_polarized_imaging_tests)

    add_executable(grite_polarized_synchrotron_tests tests/test_polarized_synchrotron.cpp)
    target_link_libraries(grite_polarized_synchrotron_tests PRIVATE simularity_core)
    add_test(NAME grite_polarized_synchrotron_tests COMMAND grite_polarized_synchrotron_tests)

    add_executable(grite_polarization_transport_tests tests/test_polarization_transport.cpp)
    target_link_libraries(grite_polarization_transport_tests PRIVATE simularity_core)
    add_test(NAME grite_polarization_transport_tests COMMAND grite_polarization_transport_tests)

    add_executable(grite_polarized_transfer_tests tests/test_polarized_transfer.cpp)
    target_link_libraries(grite_polarized_transfer_tests PRIVATE simularity_core)
    add_test(NAME grite_polarized_transfer_tests COMMAND grite_polarized_transfer_tests)

    add_executable(simularity_transfer_tests tests/test_transfer.cpp)
    target_link_libraries(simularity_transfer_tests PRIVATE simularity_core)
    add_test(NAME simularity_transfer_tests COMMAND simularity_transfer_tests)

    add_executable(simularity_gold_velocity_tests tests/test_gold_velocity.cpp)
    target_link_libraries(simularity_gold_velocity_tests PRIVATE simularity_core)
    add_test(NAME simularity_gold_velocity_tests COMMAND simularity_gold_velocity_tests)

    add_executable(simularity_grmhd_tests tests/test_grmhd.cpp)
    target_link_libraries(simularity_grmhd_tests PRIVATE simularity_core)
    add_test(NAME simularity_grmhd_tests COMMAND simularity_grmhd_tests)

    add_executable(simularity_worldline_tests tests/test_worldline.cpp)
    target_link_libraries(simularity_worldline_tests PRIVATE simularity_core)
    add_test(NAME simularity_worldline_tests COMMAND simularity_worldline_tests)
    add_executable(simularity_sky_tests tests/test_sky.cpp)
    target_link_libraries(simularity_sky_tests PRIVATE simularity_core)
    add_test(NAME simularity_sky_tests COMMAND simularity_sky_tests)
endif()

# The standalone application belongs to the engine, not the Python wheel.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_grite_cli_default ON)
else()
    set(_grite_cli_default OFF)
endif()
option(GRITE_BUILD_CLI "Build the native GRITE command-line application" ${_grite_cli_default})
if(GRITE_BUILD_CLI)
    add_executable(grite_cli cli/main.cpp cli/runfile.cpp)
    set_target_properties(grite_cli PROPERTIES OUTPUT_NAME grite)
    target_link_libraries(grite_cli PRIVATE GRITE::core)
    if(GRITE_BUILD_TESTS)
        add_executable(grite_cli_reference tests/cli_reference.cpp)
        target_link_libraries(grite_cli_reference PRIVATE simularity_core)
        add_test(NAME grite_cli_tests COMMAND "${CMAKE_COMMAND}"
            "-DGRITE_EXE=$<TARGET_FILE:grite_cli>" "-DGRITE_REFERENCE=$<TARGET_FILE:grite_cli_reference>" "-DGRITE_EXPECTED_REVISION=${GRITE_SOURCE_REVISION}" -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.cmake")
    endif()
endif()

# Standalone builds install a relocatable CMake package by default. A
# Simularity wheel build explicitly disables this to avoid shipping native
# development files in the Python distribution.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    set(_grite_install_default ON)
else()
    set(_grite_install_default OFF)
endif()
option(GRITE_INSTALL "Install GRITE headers, archive and CMake package" ${_grite_install_default})

# Optional development/downstream adapter. Default native build never
# searches for Python or pybind11.
option(GRITE_BUILD_PYTHON_BINDINGS "Build optional pybind11 adapter" OFF)
if(GRITE_BUILD_PYTHON_BINDINGS)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_native MODULE bindings/native.cpp)
    target_link_libraries(_native PRIVATE GRITE::core)
endif()

if(GRITE_INSTALL)
    install(FILES LICENSE SOURCE_PROVENANCE.md licenses/ipole-ch24-LICENSE
        DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/GRITE")
    if(GRITE_BUILD_CLI)
        install(TARGETS grite_cli RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    endif()
    set(grite_config_dir "${CMAKE_INSTALL_LIBDIR}/cmake/GRITE")
    install(TARGETS simularity_core EXPORT GRITETargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
    )
    install(DIRECTORY include/ DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp"
    )
    install(FILES "${CMAKE_CURRENT_BINARY_DIR}/generated/grite/version.hpp"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}/grite"
    )
    configure_package_config_file(cmake/GRITEConfig.cmake.in
        "${CMAKE_CURRENT_BINARY_DIR}/GRITEConfig.cmake"
        INSTALL_DESTINATION "${grite_config_dir}"
    )
    # No cross-version ABI promise for an initial, pre-1.0 package.
    write_basic_package_version_file("${CMAKE_CURRENT_BINARY_DIR}/GRITEConfigVersion.cmake"
        VERSION "${PROJECT_VERSION}" COMPATIBILITY ExactVersion
    )
    install(EXPORT GRITETargets NAMESPACE GRITE:: DESTINATION "${grite_config_dir}")
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/GRITEConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/GRITEConfigVersion.cmake"
        DESTINATION "${grite_config_dir}"
    )
endif()
