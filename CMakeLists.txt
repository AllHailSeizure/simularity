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

option(SIMULARITY_BUILD_TESTS "Build the C++ unit tests" ON)
if(SIMULARITY_BUILD_TESTS)
    enable_testing()
endif()
set(GRITE_BUILD_TESTS ${SIMULARITY_BUILD_TESTS})
set(GRITE_INSTALL OFF)
add_subdirectory(cpp)

option(SIMULARITY_BUILD_PYTHON "Build the pybind11 module simularity.ks._native" OFF)
if(SKBUILD)
    set(SIMULARITY_BUILD_PYTHON ON)
endif()

if(SIMULARITY_BUILD_PYTHON)
    find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
    find_package(pybind11 CONFIG REQUIRED)
    pybind11_add_module(_native MODULE cpp/bindings/native.cpp)
    target_link_libraries(_native PRIVATE GRITE::core)
    install(TARGETS _native LIBRARY DESTINATION simularity/ks RUNTIME DESTINATION simularity/ks)
    # Temporary Python reference implementation consumes the identical frozen
    # coefficient values. Source ownership lives in the native engine.
    file(GLOB _grite_thermal_chunks CONFIGURE_DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/cpp/src/_thermal_table_values_*.inc")
    install(FILES ${_grite_thermal_chunks} DESTINATION simularity/transfer)
endif()
