cmake_minimum_required(VERSION 3.20)
project(simularity LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

if(MSVC AND SKBUILD)
    # Keep the C++ runtime in the extension so wheel repair does not add
    # a top-level DLL directory. Use the same runtime for all targets.
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

# Simularity is an application of the separately validated GRITE engine.
# Verify the exact pinned source, including all file hashes, before compiling.
find_package(Python REQUIRED COMPONENTS Interpreter)
set(_grite_root "${CMAKE_CURRENT_SOURCE_DIR}/vendor/grite")
file(GLOB_RECURSE _grite_pin_inputs CONFIGURE_DEPENDS "${_grite_root}/*")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_grite_pin_inputs}
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/vendor_grite.py")
execute_process(
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/scripts/vendor_grite.py" --verify
    RESULT_VARIABLE _grite_pin_status OUTPUT_VARIABLE _grite_pin_message ERROR_VARIABLE _grite_pin_error
    OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _grite_pin_status EQUAL 0)
    message(FATAL_ERROR "GRITE pin verification failed: ${_grite_pin_message} ${_grite_pin_error}")
endif()
file(READ "${_grite_root}/PIN.json" _grite_pin)
string(JSON _grite_revision GET "${_grite_pin}" commit)
set(GRITE_SOURCE_REVISION "${_grite_revision}" CACHE STRING "Verified bundled GRITE revision" FORCE)
set(GRITE_BUILD_TESTS OFF)
set(GRITE_BUILD_CLI OFF)
set(GRITE_INSTALL OFF)
option(SIMULARITY_BUILD_PYTHON "Build the pybind11 module simularity.ks._native" OFF)
if(SKBUILD)
    set(SIMULARITY_BUILD_PYTHON ON)
endif()
set(GRITE_BUILD_PYTHON_BINDINGS ${SIMULARITY_BUILD_PYTHON})
add_subdirectory(vendor/grite)

if(SIMULARITY_BUILD_PYTHON)
    install(TARGETS _native LIBRARY DESTINATION simularity/ks RUNTIME DESTINATION simularity/ks)
    # Temporary Python reference implementation consumes the identical frozen
    # coefficient values. Source ownership lives in the native engine.
    file(GLOB _grite_thermal_chunks CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/vendor/grite/src/_thermal_table_values_*.inc")
    install(FILES ${_grite_thermal_chunks} DESTINATION simularity/transfer)
    install(FILES "${_grite_root}/PIN.json" "${_grite_root}/LICENSE" "${_grite_root}/SOURCE_PROVENANCE.md"
        DESTINATION simularity/grite)
    if(IS_DIRECTORY "${_grite_root}/licenses")
        install(DIRECTORY "${_grite_root}/licenses/" DESTINATION simularity/grite/licenses)
    endif()
endif()
