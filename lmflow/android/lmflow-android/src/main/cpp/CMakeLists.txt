cmake_minimum_required(VERSION 3.22.1)
project(lmflow_android_sdk LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT LMFLOW_ANDROID_SDK_DIR)
  message(FATAL_ERROR "LMFLOW_ANDROID_SDK_DIR must point to the installed android-arm64 LMFlow SDK")
endif()

set(LMFLOW_SDK_INCLUDE "${LMFLOW_ANDROID_SDK_DIR}/include")
set(LMFLOW_CORE_ARCHIVE "${LMFLOW_ANDROID_SDK_DIR}/lib/liblmflow_core.a")
set(LMFLOW_KERNELS_ARCHIVE "${LMFLOW_ANDROID_SDK_DIR}/lib/liblmflow_kernels.a")

foreach(_req IN ITEMS "${LMFLOW_SDK_INCLUDE}/lmflow/flow.h" "${LMFLOW_CORE_ARCHIVE}" "${LMFLOW_KERNELS_ARCHIVE}")
  if(NOT EXISTS "${_req}")
    message(FATAL_ERROR "Required LMFlow Android SDK artifact not found: ${_req}")
  endif()
endforeach()

# ---------------------------------------------------------------------------
# 1. liblmflow.so — Prefab-exported shared C ABI engine + bundled C++ kernels.
#    Links both liblmflow_core.a and liblmflow_kernels.a with --whole-archive
#    so every bundled kernel's static constructor runs automatically on load,
#    while --version-script + --exclude-libs,ALL hides libc++_static and Rust
#    internals so downstream apps with ANY ANDROID_STL can link lmflow::lmflow.
# ---------------------------------------------------------------------------
add_library(lmflow SHARED lmflow_link.cc)
target_include_directories(lmflow PUBLIC "${LMFLOW_SDK_INCLUDE}")
target_link_options(lmflow PRIVATE
  "SHELL:-Wl,--whole-archive ${LMFLOW_CORE_ARCHIVE} ${LMFLOW_KERNELS_ARCHIVE} -Wl,--no-whole-archive"
  "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lmflow_exports.map"
  "-Wl,-z,max-page-size=16384"
  "$<$<NOT:$<CONFIG:Debug>>:-Wl,--strip-debug>"
)
target_link_libraries(lmflow PRIVATE dl m)
set_target_properties(lmflow PROPERTIES
  LINK_DEPENDS "${LMFLOW_CORE_ARCHIVE};${LMFLOW_KERNELS_ARCHIVE};${CMAKE_CURRENT_SOURCE_DIR}/lmflow_exports.map"
)

# ---------------------------------------------------------------------------
# 2. liblmflow_jni.so — Thin Kotlin JNI bridge linked dynamically against
#    liblmflow.so so Kotlin dev.lmflow.Graph and any Prefab C++ custom kernels
#    share the exact same process-wide kernel & type registry.
# ---------------------------------------------------------------------------
add_library(lmflow_jni SHARED lmflow_jni.cc)
target_include_directories(lmflow_jni PRIVATE "${LMFLOW_SDK_INCLUDE}")
target_compile_options(lmflow_jni PRIVATE -Wall -Wextra -Werror)
target_link_options(lmflow_jni PRIVATE
  "-Wl,--exclude-libs,ALL"
  "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/lmflow_jni_exports.map"
  "-Wl,-z,max-page-size=16384"
  "$<$<NOT:$<CONFIG:Debug>>:-Wl,--strip-debug>"
)
target_link_libraries(lmflow_jni PRIVATE lmflow log)
set_target_properties(lmflow_jni PROPERTIES
  LINK_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/lmflow_jni_exports.map"
)
