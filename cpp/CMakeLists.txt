cmake_minimum_required(VERSION 3.16)

project(inferref_cpp LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
    set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
        "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# The reader and comparator are header-only and dependency-free: an engine can
# also just copy include/inferref/ into its own tree.
add_library(inferref_headers INTERFACE)
target_include_directories(inferref_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(inferref_headers INTERFACE cxx_std_17)

option(INFERREF_CPP_WERROR "Treat C++ compiler warnings as errors" OFF)
if(MSVC)
    add_compile_options(/W4 /utf-8)
    if(INFERREF_CPP_WERROR)
        add_compile_options(/WX)
    endif()
else()
    add_compile_options(-Wall -Wextra)
    if(INFERREF_CPP_WERROR)
        add_compile_options(-Werror)
    endif()
endif()

add_executable(inferref_compare examples/compare_tensors/main.cpp)
target_link_libraries(inferref_compare PRIVATE inferref_headers)

add_executable(inferref_selftest examples/selftest/main.cpp)
target_link_libraries(inferref_selftest PRIVATE inferref_headers)

add_executable(inferref_fp8_selftest examples/fp8_selftest/main.cpp)
target_link_libraries(inferref_fp8_selftest PRIVATE inferref_headers)
add_executable(inferref_packed_selftest examples/packed_selftest/main.cpp)
target_link_libraries(inferref_packed_selftest PRIVATE inferref_headers)

add_executable(inferref_testcase_selftest examples/testcase_selftest/main.cpp)
target_link_libraries(inferref_testcase_selftest PRIVATE inferref_headers)

add_executable(inferref_quantization_selftest examples/quantization_selftest/main.cpp)
target_link_libraries(inferref_quantization_selftest PRIVATE inferref_headers)

add_executable(inferref_bridge examples/runtime_bridge/main.cpp)
target_link_libraries(inferref_bridge PRIVATE inferref_headers)

add_executable(inferref_bridge_selftest examples/bridge_selftest/main.cpp)
target_link_libraries(inferref_bridge_selftest PRIVATE inferref_headers)

option(INFERREF_BUILD_SYCL "Build the native Intel XPU testcase engine" OFF)
if(INFERREF_BUILD_SYCL)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
        message(FATAL_ERROR "INFERREF_BUILD_SYCL requires an IntelLLVM SYCL compiler (for example icx-cl -fsycl)")
    endif()
    add_executable(inferref_sycl_engine examples/sycl_engine/main.cpp)
    target_link_libraries(inferref_sycl_engine PRIVATE inferref_headers)
    if(WIN32)
        # oneAPI 2026 removed the legacy /Qsycl spelling.  /fsycl works with
        # both icx-cl and older IntelLLVM releases that support SYCL.
        target_compile_options(inferref_sycl_engine PRIVATE /fsycl)
        target_link_options(inferref_sycl_engine PRIVATE /fsycl)
    else()
        target_compile_options(inferref_sycl_engine PRIVATE -fsycl)
        target_link_options(inferref_sycl_engine PRIVATE -fsycl)
    endif()
endif()

enable_testing()
add_test(NAME irtensor_selftest COMMAND inferref_selftest)
add_test(NAME fp8_selftest COMMAND inferref_fp8_selftest)
add_test(NAME packed_selftest COMMAND inferref_packed_selftest)
add_test(NAME testcase_selftest COMMAND inferref_testcase_selftest)
# The committed Python goldens are the reference for the 0.4 quantization ABI;
# passing the fixture directory makes `ctest` alone prove Python/C++ bit
# agreement instead of only the self-contained cases.
get_filename_component(INFERREF_QUANTIZATION_GOLDENS_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../tests/fixtures/cpp_quantization_goldens" ABSOLUTE)
add_test(NAME quantization_selftest
    COMMAND inferref_quantization_selftest
            ${INFERREF_QUANTIZATION_GOLDENS_DIR})
add_test(NAME bridge_selftest
    COMMAND inferref_bridge_selftest ${INFERREF_QUANTIZATION_GOLDENS_DIR})
