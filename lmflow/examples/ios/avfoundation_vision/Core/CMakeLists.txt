cmake_minimum_required(VERSION 3.18)
project(lmflow_ios_vision_core LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(LMFLOW_BUILD_NATIVE_BENCH "Build the host synthetic test and benchmark runner" ON)
set(LMFLOW_SDK_DIR "" CACHE PATH "Optional LMFlow installed SDK prefix")

if(LMFLOW_SDK_DIR)
  find_package(lmflow CONFIG REQUIRED
    PATHS "${LMFLOW_SDK_DIR}/lib/cmake/lmflow"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH
  )
else()
  find_package(lmflow CONFIG REQUIRED)
endif()

add_library(lmflow_ios_vision_core_obj OBJECT
  frame_adapter.cc
  vision_kernel.cc
  vision_engine.cc
  vision_bridge.cc
)
set_target_properties(lmflow_ios_vision_core_obj PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(lmflow_ios_vision_core_obj PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(lmflow_ios_vision_core_obj PUBLIC
  lmflow::core
  lmflow::kernels
)

if(NOT MSVC)
  target_compile_options(lmflow_ios_vision_core_obj PRIVATE -Wall -Wextra)
endif()

if(LMFLOW_BUILD_NATIVE_BENCH AND NOT IOS)
  add_executable(lmflow_ios_vision_bench
    $<TARGET_OBJECTS:lmflow_ios_vision_core_obj>
    native_bench.cc
  )
  target_include_directories(lmflow_ios_vision_bench PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(lmflow_ios_vision_bench PRIVATE
    lmflow::core
    lmflow::kernels
  )
endif()
