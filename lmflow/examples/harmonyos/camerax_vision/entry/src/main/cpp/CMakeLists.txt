cmake_minimum_required(VERSION 3.18)
project(lmflow_harmonyos_camerax_vision LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Locate the prebuilt static LMFlow SDK (headers + liblmflow_core.a +
# liblmflow_kernels.a + lmflowConfig.cmake).
#
# - On HarmonyOS (OHOS): defaults to entry/libs/lmflow-sdk/<OHOS_ARCH> built by
#   scripts/build_ohos_sdk.sh, or overridden via -DLMFLOW_OHOS_SDK_DIR=<prefix>.
#   Note: ohos.toolchain.cmake sets CMAKE_FIND_ROOT_PATH_MODE_PACKAGE=ONLY, so
#   we pass NO_CMAKE_FIND_ROOT_PATH when querying the user-supplied SDK prefix.
# - On Linux/macOS/Windows host: pass -DCMAKE_PREFIX_PATH=<host-sdk> or
#   -DLMFLOW_SDK_DIR=<host-sdk> to build and run lmflow_harmonyos_vision_bench.
if(OHOS)
  set(LMFLOW_OHOS_SDK_DIR
      "${CMAKE_CURRENT_SOURCE_DIR}/../../../libs/lmflow-sdk/${OHOS_ARCH}"
      CACHE PATH "Path to the HarmonyOS LMFlow static SDK prefix for OHOS_ARCH")
  if(NOT EXISTS "${LMFLOW_OHOS_SDK_DIR}/lib/cmake/lmflow/lmflowConfig.cmake")
    message(FATAL_ERROR
      "LMFlow HarmonyOS SDK not found at '${LMFLOW_OHOS_SDK_DIR}'. "
      "Run scripts/build_ohos_sdk.sh --abi ${OHOS_ARCH} first, or pass "
      "-DLMFLOW_OHOS_SDK_DIR=<sdk-prefix>.")
  endif()
  find_package(lmflow CONFIG REQUIRED
    PATHS "${LMFLOW_OHOS_SDK_DIR}/lib/cmake/lmflow"
    NO_DEFAULT_PATH
    NO_CMAKE_FIND_ROOT_PATH)
else()
  set(LMFLOW_SDK_DIR "" CACHE PATH "Optional host LMFlow SDK prefix")
  if(LMFLOW_SDK_DIR)
    find_package(lmflow CONFIG REQUIRED
      PATHS "${LMFLOW_SDK_DIR}/lib/cmake/lmflow"
      NO_DEFAULT_PATH)
  else()
    find_package(lmflow CONFIG REQUIRED)
  endif()
endif()

# Portable, OHOS-header-free C++ core (frame adapter + CameraVisionKernel +
# VisionEngine). Built as an OBJECT library so LMFLOW_REGISTER_KERNEL in
# vision_kernel.cc is always linked into both the NAPI .so and host tests
# without static-archive dead-stripping.
add_library(lmflow_harmonyos_vision_core_obj OBJECT
  frame_adapter.cc
  vision_kernel.cc
  vision_engine.cc
)
set_target_properties(lmflow_harmonyos_vision_core_obj PROPERTIES
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(lmflow_harmonyos_vision_core_obj PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}"
)
target_link_libraries(lmflow_harmonyos_vision_core_obj PUBLIC
  lmflow::core
  lmflow::kernels
)

if(OHOS)
  add_library(lmflow_camerax_vision SHARED
    $<TARGET_OBJECTS:lmflow_harmonyos_vision_core_obj>
    camera_session.cc
    napi_bridge.cc
  )
  target_include_directories(lmflow_camerax_vision PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
  )
  target_link_libraries(lmflow_camerax_vision PRIVATE
    lmflow::core
    lmflow::kernels
    libace_napi.z.so
    libhilog_ndk.z.so
    libohcamera.so
    libohimage.so
    libimage_receiver.so
    libnative_buffer.so
  )
else()
  option(LMFLOW_BUILD_NATIVE_BENCH "Build host synthetic test & benchmark executable" ON)
  if(LMFLOW_BUILD_NATIVE_BENCH)
    add_executable(lmflow_harmonyos_vision_bench
      $<TARGET_OBJECTS:lmflow_harmonyos_vision_core_obj>
      native_bench.cc
    )
    target_include_directories(lmflow_harmonyos_vision_bench PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}"
    )
    target_link_libraries(lmflow_harmonyos_vision_bench PRIVATE
      lmflow::core
      lmflow::kernels
    )
  endif()
endif()
