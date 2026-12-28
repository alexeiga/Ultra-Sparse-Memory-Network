cmake_minimum_required(VERSION 3.16)
project(ultramem_router LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 17)
set(RUN_MODE npu)
set(SOC_VERSION Ascend950PR_9579 CACHE STRING "Board target")
set(ASCEND_CANN_PACKAGE_PATH "$ENV{ASCEND_HOME_PATH}" CACHE PATH "Toolkit")
include("${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
# Keep task types separate. The 9.2.0 generator shares the default across
# entry points in a translation unit, including their AIC:AIV launch ratios.
foreach(stage axes pairs fused)
  ascendc_library(${stage} SHARED ${stage}.cpp)
  ascendc_compile_options(${stage} PRIVATE "SHELL:-mllvm -cce-aicore-record-overflow=false")
endforeach()
