cmake_minimum_required(VERSION 3.16)

project(inferref_cpp VERSION 0.15.1 LANGUAGES CXX)

set(INFERREF_IS_TOP_LEVEL OFF)
if(CMAKE_CURRENT_SOURCE_DIR STREQUAL CMAKE_SOURCE_DIR)
    set(INFERREF_IS_TOP_LEVEL ON)
endif()

if(INFERREF_IS_TOP_LEVEL)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build." FORCE)
        set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS
            "Debug" "Release" "MinSizeRel" "RelWithDebInfo")
    endif()

    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# The reader and comparator are header-only and dependency-free: an engine can
# also just copy include/inferref/ into its own tree.
add_library(inferref_headers INTERFACE)
add_library(inferref::headers ALIAS inferref_headers)
set_target_properties(inferref_headers PROPERTIES EXPORT_NAME headers)
target_include_directories(inferref_headers INTERFACE
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_compile_features(inferref_headers INTERFACE cxx_std_17)

option(INFERREF_CPP_WERROR "Treat C++ compiler warnings as errors" OFF)
option(INFERREF_BUILD_EXAMPLES "Build InferRef C++ example executables" ${INFERREF_IS_TOP_LEVEL})
option(INFERREF_BUILD_TESTS "Build and register InferRef C++ self-tests" ${INFERREF_IS_TOP_LEVEL})
option(INFERREF_INSTALL "Install InferRef C++ headers and CMake package files" ${INFERREF_IS_TOP_LEVEL})
option(INFERREF_BUILD_SYCL "Build the native Intel XPU testcase engine" OFF)

function(inferref_apply_warning_flags target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /utf-8)
        if(INFERREF_CPP_WERROR)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra)
        if(INFERREF_CPP_WERROR)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

if(INFERREF_BUILD_EXAMPLES)
    add_executable(inferref_compare examples/compare_tensors/main.cpp)
    target_link_libraries(inferref_compare PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_compare)

    add_executable(inferref_bridge examples/runtime_bridge/main.cpp)
    target_link_libraries(inferref_bridge PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_bridge)
endif()

if(INFERREF_BUILD_SYCL)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "IntelLLVM")
        message(FATAL_ERROR "INFERREF_BUILD_SYCL requires an IntelLLVM SYCL compiler (for example icx-cl -fsycl)")
    endif()
    add_executable(inferref_sycl_engine examples/sycl_engine/main.cpp)
    target_link_libraries(inferref_sycl_engine PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_sycl_engine)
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

if(INFERREF_BUILD_TESTS)
    add_executable(inferref_selftest examples/selftest/main.cpp)
    target_link_libraries(inferref_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_selftest)

    add_executable(inferref_fp8_selftest examples/fp8_selftest/main.cpp)
    target_link_libraries(inferref_fp8_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_fp8_selftest)

    add_executable(inferref_packed_selftest examples/packed_selftest/main.cpp)
    target_link_libraries(inferref_packed_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_packed_selftest)

    add_executable(inferref_testcase_selftest examples/testcase_selftest/main.cpp)
    target_link_libraries(inferref_testcase_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_testcase_selftest)

    add_executable(inferref_quantization_selftest examples/quantization_selftest/main.cpp)
    target_link_libraries(inferref_quantization_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_quantization_selftest)

    add_executable(inferref_bridge_selftest examples/bridge_selftest/main.cpp)
    target_link_libraries(inferref_bridge_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_bridge_selftest)

    add_executable(inferref_sdk_ergonomics_selftest examples/sdk_ergonomics_selftest/main.cpp)
    target_link_libraries(inferref_sdk_ergonomics_selftest PRIVATE inferref::headers)
    inferref_apply_warning_flags(inferref_sdk_ergonomics_selftest)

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
    add_test(NAME sdk_ergonomics_selftest
        COMMAND inferref_sdk_ergonomics_selftest)
endif()

if(INFERREF_INSTALL)
    set(INFERREF_INSTALL_CMAKEDIR "${CMAKE_INSTALL_DATADIR}/cmake/inferref_cpp")

    install(TARGETS inferref_headers
        EXPORT inferref_cppTargets
    )

    install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/inferref"
        DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    )

    install(EXPORT inferref_cppTargets
        FILE inferref_cppTargets.cmake
        NAMESPACE inferref::
        DESTINATION "${INFERREF_INSTALL_CMAKEDIR}"
    )

    set(INFERREF_CONFIG_IN "${CMAKE_CURRENT_BINARY_DIR}/inferref_cppConfig.cmake.in")
    file(WRITE "${INFERREF_CONFIG_IN}"
"@PACKAGE_INIT@\n\ninclude(\"\${CMAKE_CURRENT_LIST_DIR}/inferref_cppTargets.cmake\")\n\ncheck_required_components(inferref_cpp)\n"
    )

    configure_package_config_file(
        "${INFERREF_CONFIG_IN}"
        "${CMAKE_CURRENT_BINARY_DIR}/inferref_cppConfig.cmake"
        INSTALL_DESTINATION "${INFERREF_INSTALL_CMAKEDIR}"
        NO_SET_AND_CHECK_MACRO
    )

    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/inferref_cppConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
        ARCH_INDEPENDENT
    )

    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/inferref_cppConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/inferref_cppConfigVersion.cmake"
        DESTINATION "${INFERREF_INSTALL_CMAKEDIR}"
    )
endif()
