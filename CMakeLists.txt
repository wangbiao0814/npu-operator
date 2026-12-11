cmake_minimum_required(VERSION 3.16)
project(cube_vector_fusion LANGUAGES C CXX)
# CANN passes this value to merge_mix_obj.sh as the argument to --build-type.
if("${CMAKE_BUILD_TYPE}" STREQUAL "")
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type for the Ascend C kernels" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(RUN_MODE "npu" CACHE STRING "Ascend C execution backend")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "Sourced CANN toolkit")
if("${SOC_VERSION}" STREQUAL "")
  set(SOC_VERSION Ascend910_9382)
endif()
set(SOC_VERSION "${SOC_VERSION}" CACHE STRING "Exact A3 SoC name from npu-smi" FORCE)
string(TOLOWER "${SOC_VERSION}" _soc)
if(NOT _soc MATCHES "^ascend910_93[0-9a-z]+$")
  message(FATAL_ERROR "Set SOC_VERSION to the Ascend910_93xx name for your A3 chip.")
endif()
find_file(ASCENDC_MODULE ascendc.cmake
  PATHS "${ASCEND_CANN_PACKAGE_PATH}/tools/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
        "${ASCEND_CANN_PACKAGE_PATH}/ascendc_devkit/tikcpp/samples/cmake"
  NO_DEFAULT_PATH)
if(NOT ASCENDC_MODULE)
  message(FATAL_ERROR "Source the CANN toolkit environment or set ASCEND_CANN_PACKAGE_PATH to its installation.")
endif()
get_filename_component(ASCENDC_CMAKE_DIR "${ASCENDC_MODULE}" DIRECTORY)
include("${ASCENDC_MODULE}")
ascendc_library(cvf_kernels STATIC
  "${CMAKE_CURRENT_SOURCE_DIR}/device/cube_body.cpp"
  "${CMAKE_CURRENT_SOURCE_DIR}/device/vector_tail.cpp")
if(TARGET cvf_kernels_preprocess)
  ExternalProject_Add_Step(cvf_kernels_preprocess refresh_link_inputs
    COMMAND "${CMAKE_COMMAND}" "-Dpreprocess_dir=<BINARY_DIR>"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/refresh_link_inputs.cmake"
    DEPENDEES configure
    DEPENDERS build
    ALWAYS TRUE)
endif()
ascendc_include_directories(cvf_kernels PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/native")
add_library(cvf SHARED native/runner.cpp)
add_dependencies(cvf cvf_kernels)
target_include_directories(cvf PRIVATE
  "${CMAKE_BINARY_DIR}/include" "${ASCEND_CANN_PACKAGE_PATH}/include"
  "${ASCEND_CANN_PACKAGE_PATH}/include/experiment" "${ASCEND_CANN_PACKAGE_PATH}/include/experiment/platform")
target_link_directories(cvf PRIVATE "${ASCEND_CANN_PACKAGE_PATH}/lib64")
target_compile_definitions(cvf PRIVATE _GLIBCXX_USE_CXX11_ABI=0)
if(TARGET host_intf_pub)
  target_link_libraries(cvf PRIVATE host_intf_pub)
endif()
target_link_libraries(cvf PRIVATE cvf_kernels ascendcl tiling_api platform register ascendalog dl)
set_target_properties(cvf PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
