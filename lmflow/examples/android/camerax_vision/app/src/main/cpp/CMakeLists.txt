cmake_minimum_required(VERSION 3.22.1)
project(lmflow_camerax_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Point LMFLOW_SDK_DIR to the unpacked lmflow-v0.5.1-android-arm64.tar.gz directory
# (or pass -DCMAKE_PREFIX_PATH=<sdk_dir>). Gradle sets LMFLOW_SDK_DIR automatically.
set(LMFLOW_SDK_DIR "" CACHE PATH "Path to unpacked prebuilt LMFlow native SDK")
option(LMFLOW_BUILD_NATIVE_BENCH "Build standalone native test/benchmark executable" OFF)

if(LMFLOW_SDK_DIR)
  if(NOT EXISTS "${LMFLOW_SDK_DIR}/lib/cmake/lmflow/lmflowConfig.cmake")
    message(FATAL_ERROR
      "LMFLOW_SDK_DIR='${LMFLOW_SDK_DIR}' does not contain lib/cmake/lmflow/lmflowConfig.cmake. "
      "Download lmflow-v0.5.1-android-arm64.tar.gz or run Gradle :app:downloadLmflowSdk.")
  endif()
  list(PREPEND CMAKE_PREFIX_PATH "${LMFLOW_SDK_DIR}")
  list(PREPEND CMAKE_FIND_ROOT_PATH "${LMFLOW_SDK_DIR}")
  find_package(lmflow REQUIRED CONFIG NO_CMAKE_FIND_ROOT_PATH PATHS "${LMFLOW_SDK_DIR}")
else()
  find_package(lmflow REQUIRED CONFIG NO_CMAKE_FIND_ROOT_PATH)
endif()

add_library(lmflow_camerax_core STATIC
  vision_kernel.cc
  vision_engine.cc
)
target_include_directories(lmflow_camerax_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(lmflow_camerax_core PUBLIC lmflow::kernels)
if(ANDROID)
  target_link_libraries(lmflow_camerax_core PUBLIC log)
endif()

if(ANDROID)
  add_library(lmflow_camerax_jni SHARED
    jni_bridge.cc
  )
  target_link_libraries(lmflow_camerax_jni PRIVATE
    lmflow_camerax_core
    android
    jnigraphics
    log
  )
  target_compile_options(lmflow_camerax_jni PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()

if(LMFLOW_BUILD_NATIVE_BENCH)
  add_executable(lmflow_camerax_bench
    native_bench.cc
  )
  target_link_libraries(lmflow_camerax_bench PRIVATE lmflow_camerax_core)
  target_compile_options(lmflow_camerax_bench PRIVATE -Wall -Wextra -Wno-unused-parameter)
endif()
