# Cargo builds the pure Rust static core. CMake builds the optional C++ kernels
# and exposes static/shared variants selected by LMFLOW_BUILD_SHARED_LIBS.

set(_lmflow_optimized "$<OR:$<CONFIG:Release>,$<CONFIG:RelWithDebInfo>,$<CONFIG:MinSizeRel>>")

set(_lmflow_build_python_ffmpeg_plugins OFF)
set(_lmflow_build_cli_ffmpeg_plugins OFF)

# Python loads the bundled base/image kernels from a plugin too. Plugins resolve
# the host engine at runtime, so the Python extension needs the shared engine.
if(LMFLOW_BUILD_PYTHON AND NOT LMFLOW_BUILD_SHARED_LIBS)
  message(FATAL_ERROR "LMFLOW_BUILD_PYTHON requires LMFLOW_BUILD_SHARED_LIBS=ON")
endif()

if(LMFLOW_BUILD_FFMPEG_PLUGINS)
  if(LMFLOW_BUILD_PYTHON)
    set(_lmflow_build_python_ffmpeg_plugins ON)
  endif()
  if(LMFLOW_BUILD_CLI)
    set(_lmflow_build_cli_ffmpeg_plugins ON)
  endif()
  if(NOT _lmflow_build_python_ffmpeg_plugins AND
     NOT _lmflow_build_cli_ffmpeg_plugins)
    message(FATAL_ERROR
      "LMFLOW_BUILD_FFMPEG_PLUGINS requires LMFLOW_BUILD_PYTHON=ON or LMFLOW_BUILD_CLI=ON")
  endif()
endif()

if(MSVC)
  set(LMFLOW_CORE_BUILD_FILENAME "lmflow.lib")
  set(LMFLOW_CORE_INSTALL_FILENAME "lmflow_core_static.lib")
else()
  set(LMFLOW_CORE_BUILD_FILENAME "liblmflow.a")
  set(LMFLOW_CORE_INSTALL_FILENAME "liblmflow_core.a")
endif()

if(LMFLOW_RUST_TARGET)
  set(_lmflow_rust_target_dir "${LMFLOW_SRC}/core/target/${LMFLOW_RUST_TARGET}")
  set(_lmflow_rust_target_args --target "${LMFLOW_RUST_TARGET}")
else()
  set(_lmflow_rust_target_dir "${LMFLOW_SRC}/core/target")
  set(_lmflow_rust_target_args)
endif()
set(LMFLOW_CORE_LIB
    "${_lmflow_rust_target_dir}/$<IF:${_lmflow_optimized},release,debug>/${LMFLOW_CORE_BUILD_FILENAME}")
set(_lmflow_core_debug "${_lmflow_rust_target_dir}/debug/${LMFLOW_CORE_BUILD_FILENAME}")
set(_lmflow_core_release "${_lmflow_rust_target_dir}/release/${LMFLOW_CORE_BUILD_FILENAME}")

find_program(CARGO cargo REQUIRED)
find_package(Threads REQUIRED)

add_custom_target(flow_engine ALL
  BYPRODUCTS "${LMFLOW_CORE_LIB}"
  COMMAND ${CARGO} build "$<${_lmflow_optimized}:--release>" ${_lmflow_rust_target_args}
  WORKING_DIRECTORY "${LMFLOW_SRC}/core"
  COMMENT "cargo build ($<IF:${_lmflow_optimized},release,dev> profile) — pure Rust core"
  COMMAND_EXPAND_LISTS VERBATIM USES_TERMINAL)

add_library(lmflow_core_static STATIC IMPORTED GLOBAL)
set_target_properties(lmflow_core_static PROPERTIES
  IMPORTED_CONFIGURATIONS "DEBUG;RELEASE"
  IMPORTED_LOCATION_DEBUG "${_lmflow_core_debug}"
  IMPORTED_LOCATION_RELEASE "${_lmflow_core_release}"
  IMPORTED_LOCATION "${_lmflow_core_debug}"
  MAP_IMPORTED_CONFIG_RELWITHDEBINFO Release
  MAP_IMPORTED_CONFIG_MINSIZEREL Release)
target_include_directories(lmflow_core_static INTERFACE
  "$<BUILD_INTERFACE:${LMFLOW_SRC}/include>"
  "$<INSTALL_INTERFACE:include>")
target_link_libraries(lmflow_core_static INTERFACE Threads::Threads)
if(WIN32)
  # Rust std uses WaitOnAddress / WakeByAddress* for Windows synchronization.
  target_link_libraries(lmflow_core_static INTERFACE kernel32 ntdll userenv ws2_32 dbghelp synchronization)
else()
  target_link_libraries(lmflow_core_static INTERFACE ${CMAKE_DL_LIBS} m)
endif()
if(MSVC)
  target_compile_options(lmflow_core_static INTERFACE /MD)
endif()
add_library(lmflow::core_static ALIAS lmflow_core_static)

function(_lmflow_whole_archive target)
  set(_libraries ${ARGN})
  if(MSVC)
    target_link_libraries(${target} PRIVATE ${_libraries})
    foreach(_library IN LISTS _libraries)
      target_link_options(${target} PRIVATE "/WHOLEARCHIVE:$<TARGET_FILE:${_library}>")
    endforeach()
  elseif(APPLE)
    target_link_libraries(${target} PRIVATE ${_libraries})
    foreach(_library IN LISTS _libraries)
      target_link_options(${target} PRIVATE
        "SHELL:-Wl,-force_load,$<TARGET_FILE:${_library}>")
    endforeach()
  else()
    target_link_libraries(${target} PRIVATE
      "-Wl,--whole-archive" ${_libraries} "-Wl,--no-whole-archive")
  endif()
endfunction()

function(_lmflow_interface_whole_archive target library)
  if(MSVC)
    target_link_libraries(${target} INTERFACE ${library})
    target_link_options(${target} INTERFACE "/WHOLEARCHIVE:$<TARGET_FILE:${library}>")
  elseif(APPLE)
    target_link_libraries(${target} INTERFACE ${library})
    target_link_options(${target} INTERFACE
      "SHELL:-Wl,-force_load,$<TARGET_FILE:${library}>")
  else()
    # 括号必须是**原子**的:把 --whole-archive / 档案 / --no-whole-archive 作为
    # target_link_libraries 的三个独立条目时,CMake 不保证它们在命令行上相邻,而且会把
    # 重复的裸标志去重。于是**两个**这样的 INTERFACE 目标出现在同一链接闭包里就会塌:
    # 实测 Android 上出现过「档案被提到括号外、括号变空」,静态注册随之静默消失
    # (症状是 `kernel ... not registered`,而 x86 上同一份 CMake 恰好排对、看不出问题)。
    # 用 SHELL: 把三个 token 连同 $<TARGET_FILE:> 放进一条 link option,它们就不可分离,
    # 也不会被跨目标去重 —— 与上面 MSVC / APPLE 两支同一思路。
    target_link_libraries(${target} INTERFACE ${library})
    target_link_options(${target} INTERFACE
      "SHELL:-Wl,--whole-archive $<TARGET_FILE:${library}> -Wl,--no-whole-archive")
  endif()
endfunction()

function(_lmflow_add_windows_exports target)
  if(NOT MSVC)
    return()
  endif()

  file(STRINGS "${LMFLOW_SRC}/include/lmflow/flow.h" _lmflow_header_lines
       REGEX "^[A-Za-z_][A-Za-z0-9_ *]*lmflow_[a-z_0-9]+\\(")
  set(_lmflow_exports)
  foreach(_line IN LISTS _lmflow_header_lines)
    string(REGEX MATCH "lmflow_[a-z_0-9]+" _symbol "${_line}")
    if(_symbol)
      list(APPEND _lmflow_exports "${_symbol}")
    endif()
  endforeach()
  if(LMFLOW_BUILD_PYTHON)
    # In-repo Python binding symbols, intentionally absent from public flow.h / C ABI v6.
    list(APPEND _lmflow_exports
      lmflow_internal_graph_close
      lmflow_internal_is_graph_callback)
  endif()
  list(REMOVE_DUPLICATES _lmflow_exports)
  list(SORT _lmflow_exports)

  set(_def "${CMAKE_CURRENT_BINARY_DIR}/${target}.def")
  file(WRITE "${_def}" "EXPORTS\n")
  foreach(_symbol IN LISTS _lmflow_exports)
    file(APPEND "${_def}" "  ${_symbol}\n")
  endforeach()
  target_sources(${target} PRIVATE "${_def}")
endfunction()

file(GLOB _lmflow_base_kernel_sources CONFIGURE_DEPENDS
     "${LMFLOW_SRC}/cpp/kernels/*.cc"
     "${LMFLOW_SRC}/cpp/kernels/cv/*.cc")

set(LMFLOW_FFMPEG_ROOT "" CACHE PATH
  "Optional FFmpeg installation prefix containing include/ and lib/ (used on Windows or when pkg-config is unavailable)")

function(_lmflow_read_ffmpeg_major inc_dir subdir macro out_var)
  set(_major "")
  foreach(_hdr IN ITEMS "version_major.h" "version.h")
    set(_hdr_path "${inc_dir}/${subdir}/${_hdr}")
    if(EXISTS "${_hdr_path}")
      file(STRINGS "${_hdr_path}" _matches
        REGEX "^#[ \t]*define[ \t]+${macro}[ \t]+[0-9]+")
      if(_matches)
        list(GET _matches 0 _line)
        string(REGEX REPLACE
          "^#[ \t]*define[ \t]+${macro}[ \t]+([0-9]+).*$" "\\1"
          _major "${_line}")
        break()
      endif()
    endif()
  endforeach()
  set(${out_var} "${_major}" PARENT_SCOPE)
endfunction()

# Discover FFmpeg headers (and import libraries when need_libs is TRUE) directly
# from LMFLOW_FFMPEG_ROOT / FFMPEG_ROOT / CMAKE_PREFIX_PATH without pkg-config.
# Used primarily on Windows MSVC where pkg-config is typically absent or emits
# POSIX paths from MSYS2/Strawberry Perl.
function(_lmflow_find_ffmpeg_manual require_v7 need_libs found_var)
  set(${found_var} FALSE PARENT_SCOPE)
  set(_hints)
  foreach(_candidate IN ITEMS
      "${LMFLOW_FFMPEG_ROOT}" "${FFMPEG_ROOT}"
      "$ENV{LMFLOW_FFMPEG_ROOT}" "$ENV{FFMPEG_ROOT}")
    if(_candidate)
      list(APPEND _hints "${_candidate}")
    endif()
  endforeach()

  unset(_lmflow_ff_inc CACHE)
  find_path(_lmflow_ff_inc NAMES libavformat/avformat.h
    HINTS ${_hints}
    PATH_SUFFIXES include)
  if(NOT _lmflow_ff_inc)
    return()
  endif()

  _lmflow_read_ffmpeg_major("${_lmflow_ff_inc}" libavformat LIBAVFORMAT_VERSION_MAJOR _v_avformat)
  _lmflow_read_ffmpeg_major("${_lmflow_ff_inc}" libavcodec LIBAVCODEC_VERSION_MAJOR _v_avcodec)
  _lmflow_read_ffmpeg_major("${_lmflow_ff_inc}" libavutil LIBAVUTIL_VERSION_MAJOR _v_avutil)
  _lmflow_read_ffmpeg_major("${_lmflow_ff_inc}" libavdevice LIBAVDEVICE_VERSION_MAJOR _v_avdevice)
  _lmflow_read_ffmpeg_major("${_lmflow_ff_inc}" libswresample LIBSWRESAMPLE_VERSION_MAJOR _v_swresample)
  _lmflow_read_ffmpeg_major("${_lmflow_ff_inc}" libswscale LIBSWSCALE_VERSION_MAJOR _v_swscale)

  foreach(_v IN ITEMS _v_avformat _v_avcodec _v_avutil _v_avdevice _v_swresample _v_swscale)
    if(NOT ${_v})
      return()
    endif()
  endforeach()

  if(require_v7)
    if(NOT (_v_avformat EQUAL 61 AND _v_avcodec EQUAL 61 AND _v_avutil EQUAL 59 AND
            _v_avdevice EQUAL 61 AND _v_swresample EQUAL 5 AND _v_swscale EQUAL 8))
      return()
    endif()
  else()
    if(_v_avformat LESS 59 OR _v_avcodec LESS 59 OR _v_avutil LESS 57 OR
       _v_avdevice LESS 59 OR _v_swresample LESS 4 OR _v_swscale LESS 5)
      return()
    endif()
  endif()

  set(_libs)
  if(need_libs)
    foreach(_comp IN ITEMS avformat avcodec avutil avdevice swresample swscale)
      set(_var "_lmflow_ff_lib_${_comp}")
      unset(${_var} CACHE)
      find_library(${_var} NAMES ${_comp} lib${_comp}
        HINTS ${_hints}
        PATH_SUFFIXES lib lib64)
      if(NOT ${_var})
        return()
      endif()
      list(APPEND _libs "${${_var}}")
    endforeach()
  endif()

  set(_bin_dir "")
  if(WIN32)
    unset(_lmflow_ff_avutil_dll CACHE)
    find_file(_lmflow_ff_avutil_dll NAMES "avutil-${_v_avutil}.dll"
      HINTS ${_hints}
      PATH_SUFFIXES bin)
    if(_lmflow_ff_avutil_dll)
      get_filename_component(_bin_dir "${_lmflow_ff_avutil_dll}" DIRECTORY)
    endif()
  endif()

  set(LMFLOW_FFMPEG_INCLUDE_DIRS "${_lmflow_ff_inc}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_CFLAGS_OTHER "" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_LIBRARY_DIRS "" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_LINK_LIBS "${_libs}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_BIN_DIR "${_bin_dir}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_AVUTIL_MAJOR "${_v_avutil}" PARENT_SCOPE)
  set(${found_var} TRUE PARENT_SCOPE)
endfunction()

function(_lmflow_find_ffmpeg_pkgconfig require_v7 found_var)
  set(${found_var} FALSE PARENT_SCOPE)
  find_package(PkgConfig QUIET)
  if(NOT PKG_CONFIG_FOUND)
    return()
  endif()
  if(require_v7)
    set(_pfx "FFMPEG_V7")
    pkg_check_modules(${_pfx} QUIET IMPORTED_TARGET
      libavformat>=61 libavcodec>=61 libavutil>=59 libavdevice>=61
      libswresample>=5 libswscale>=8)
    if(NOT ${_pfx}_FOUND OR
       ${_pfx}_libavformat_VERSION VERSION_GREATER_EQUAL 62 OR
       ${_pfx}_libavcodec_VERSION VERSION_GREATER_EQUAL 62 OR
       ${_pfx}_libavutil_VERSION VERSION_GREATER_EQUAL 60 OR
       ${_pfx}_libavdevice_VERSION VERSION_GREATER_EQUAL 62 OR
       ${_pfx}_libswresample_VERSION VERSION_GREATER_EQUAL 6 OR
       ${_pfx}_libswscale_VERSION VERSION_GREATER_EQUAL 9)
      return()
    endif()
  else()
    set(_pfx "FFMPEG_CLI")
    pkg_check_modules(${_pfx} QUIET IMPORTED_TARGET
      libavformat>=59 libavcodec>=59 libavutil>=57 libavdevice>=59
      libswresample>=4 libswscale>=5)
    if(NOT ${_pfx}_FOUND)
      return()
    endif()
  endif()

  string(REGEX MATCH "^[0-9]+" _v_avutil "${${_pfx}_libavutil_VERSION}")
  set(LMFLOW_FFMPEG_INCLUDE_DIRS "${${_pfx}_INCLUDE_DIRS}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_CFLAGS_OTHER "${${_pfx}_CFLAGS_OTHER}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_LIBRARY_DIRS "${${_pfx}_LIBRARY_DIRS}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_LINK_LIBS "PkgConfig::${_pfx}" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_BIN_DIR "" PARENT_SCOPE)
  set(LMFLOW_FFMPEG_AVUTIL_MAJOR "${_v_avutil}" PARENT_SCOPE)
  set(${found_var} TRUE PARENT_SCOPE)
endfunction()

macro(_lmflow_find_ffmpeg require_v7 need_libs found_var)
  set(${found_var} FALSE)
  if(WIN32)
    _lmflow_find_ffmpeg_manual(${require_v7} ${need_libs} ${found_var})
    if(NOT ${found_var})
      _lmflow_find_ffmpeg_pkgconfig(${require_v7} ${found_var})
    endif()
  else()
    _lmflow_find_ffmpeg_pkgconfig(${require_v7} ${found_var})
    if(NOT ${found_var})
      _lmflow_find_ffmpeg_manual(${require_v7} ${need_libs} ${found_var})
    endif()
  endif()
endmacro()

set(LMFLOW_FFMPEG_INCLUDE_DIRS "")
set(LMFLOW_FFMPEG_CFLAGS_OTHER "")
set(LMFLOW_FFMPEG_LIBRARY_DIRS "")
set(LMFLOW_FFMPEG_LINK_LIBS "")
set(LMFLOW_FFMPEG_BIN_DIR "")
set(LMFLOW_FFMPEG_AVUTIL_MAJOR "")

if(_lmflow_build_python_ffmpeg_plugins)
  # Python plugins load the user's FFmpeg at runtime. They are compiled against
  # FFmpeg 7.x, but Python-only source builds remain usable when those
  # development files are unavailable (or when only an older ABI is installed).
  # When CLI plugins are also requested, fall back to their FFmpeg 5.1+ minimum
  # and disable only the Python plugins if FFmpeg 7.x is unavailable.
  _lmflow_find_ffmpeg(TRUE "${_lmflow_build_cli_ffmpeg_plugins}" _lmflow_ffmpeg_v7_found)
  if(NOT _lmflow_ffmpeg_v7_found)
    if(_lmflow_build_cli_ffmpeg_plugins)
      _lmflow_find_ffmpeg(FALSE TRUE _lmflow_ffmpeg_cli_found)
      if(NOT _lmflow_ffmpeg_cli_found)
        message(FATAL_ERROR
          "FFmpeg 5.1+ development libraries not found for CLI plugins; install FFmpeg dev libraries or set LMFLOW_FFMPEG_ROOT")
      endif()
    endif()
    message(WARNING
      "FFmpeg 7.x development libraries not found; Python FFmpeg kernels disabled")
    set(_lmflow_build_python_ffmpeg_plugins OFF)
  endif()
elseif(_lmflow_build_cli_ffmpeg_plugins)
  _lmflow_find_ffmpeg(FALSE TRUE _lmflow_ffmpeg_cli_found)
  if(NOT _lmflow_ffmpeg_cli_found)
    message(FATAL_ERROR
      "FFmpeg 5.1+ development libraries not found for CLI plugins; install FFmpeg dev libraries or set LMFLOW_FFMPEG_ROOT")
  endif()
endif()

if(_lmflow_build_cli_ffmpeg_plugins)
  add_library(lmflow_ffmpeg_libs INTERFACE)
  if(LMFLOW_FFMPEG_LINK_LIBS MATCHES "^PkgConfig::")
    target_link_libraries(lmflow_ffmpeg_libs INTERFACE ${LMFLOW_FFMPEG_LINK_LIBS})
  else()
    target_include_directories(lmflow_ffmpeg_libs INTERFACE ${LMFLOW_FFMPEG_INCLUDE_DIRS})
    target_compile_options(lmflow_ffmpeg_libs INTERFACE ${LMFLOW_FFMPEG_CFLAGS_OTHER})
    target_link_libraries(lmflow_ffmpeg_libs INTERFACE ${LMFLOW_FFMPEG_LINK_LIBS})
  endif()
endif()

# Static SDK consumers may still opt into the bundled kernel archive explicitly;
# CLI and Python hosts always load the same implementations from plugins.
add_library(lmflow_kernels_archive STATIC ${_lmflow_base_kernel_sources})
set_target_properties(lmflow_kernels_archive PROPERTIES
  OUTPUT_NAME lmflow_kernels
  POSITION_INDEPENDENT_CODE ON)
target_include_directories(lmflow_kernels_archive
  PUBLIC
    "$<BUILD_INTERFACE:${LMFLOW_SRC}/include>"
    "$<INSTALL_INTERFACE:include>"
  PRIVATE
    "${LMFLOW_ROOT}/third_party/stb"
    "${LMFLOW_SRC}/cpp/kernels")
target_link_libraries(lmflow_kernels_archive PUBLIC lmflow_core_static)
add_dependencies(lmflow_kernels_archive flow_engine)
if(LMFLOW_BUILD_PYTHON)
  # Python loads bundled kernels from lmflow_python_cpp_plugin rather than the
  # static SDK archive. Keep the target available if linked explicitly, without
  # compiling it on default wheel builds.
  set_target_properties(lmflow_kernels_archive PROPERTIES EXCLUDE_FROM_ALL TRUE)
endif()

# Keep the ABI/macro assertions under compilation without registering
# AbiProbeKernel in the default runtime registry.
add_library(lmflow_abi_assert OBJECT "${LMFLOW_SRC}/cpp/abi_assert.cc")
target_include_directories(lmflow_abi_assert PRIVATE "${LMFLOW_SRC}/include")
add_dependencies(lmflow_abi_assert flow_engine)
add_dependencies(lmflow_kernels_archive lmflow_abi_assert)

add_library(lmflow_kernels INTERFACE)
_lmflow_interface_whole_archive(lmflow_kernels lmflow_kernels_archive)
target_include_directories(lmflow_kernels INTERFACE
  "$<BUILD_INTERFACE:${LMFLOW_SRC}/include>"
  "$<INSTALL_INTERFACE:include>")
add_library(lmflow::kernels ALIAS lmflow_kernels)

if(LMFLOW_BUILD_SHARED_LIBS)
  add_library(lmflow_core_shared SHARED "${LMFLOW_ROOT}/cmake/lmflow_link.cc")
  set_target_properties(lmflow_core_shared PROPERTIES
    OUTPUT_NAME lmflow_core)
  target_include_directories(lmflow_core_shared PUBLIC
    "$<BUILD_INTERFACE:${LMFLOW_SRC}/include>"
    "$<INSTALL_INTERFACE:include>")
  add_dependencies(lmflow_core_shared flow_engine)
  _lmflow_whole_archive(lmflow_core_shared lmflow_core_static)
  _lmflow_add_windows_exports(lmflow_core_shared)
  add_library(lmflow::core ALIAS lmflow_core_shared)

  if(LMFLOW_BUILD_PYTHON)
    # The Python extension is only a thin host: bundled base/image kernels are
    # loaded from the same plugin model used by the CLI.
    function(_lmflow_add_python_kernel_plugin target entry)
      add_library(${target} MODULE "${entry}" ${ARGN})
      set_target_properties(${target} PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME "${target}"
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python")
      if(WIN32)
        set_property(TARGET ${target} PROPERTY PREFIX "")
      endif()
      target_compile_features(${target} PRIVATE cxx_std_17)
      target_compile_definitions(${target} PRIVATE LMFLOW_KERNEL_PLUGIN=1)
      target_include_directories(${target} PRIVATE
        "${LMFLOW_SRC}/include"
        "${LMFLOW_SRC}/cpp/plugins"
        "${LMFLOW_SRC}/cpp/kernels"
        "${LMFLOW_ROOT}/third_party/stb")
      target_link_libraries(${target} PRIVATE lmflow::core ${CMAKE_DL_LIBS})
      if(APPLE)
        set_property(TARGET ${target} PROPERTY SUFFIX ".dylib")
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH "@loader_path")
      elseif(UNIX)
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH "$ORIGIN")
        set_property(TARGET ${target} PROPERTY BUILD_RPATH_USE_ORIGIN TRUE)
      endif()
    endfunction()

    _lmflow_add_python_kernel_plugin(lmflow_python_cpp_plugin
      "${LMFLOW_SRC}/cpp/plugins/bundled.cc"
      ${_lmflow_base_kernel_sources})
    set_target_properties(lmflow_python_cpp_plugin PROPERTIES
      OUTPUT_NAME "lmflow_cpp_plugin")
  endif()

  if(_lmflow_build_python_ffmpeg_plugins)
    # Python FFmpeg kernels are optional plugins. They use the shared engine and
    # load the user's FFmpeg 7.x libraries at registration time, so neither the
    # extension nor these plugins has a link-time FFmpeg dependency.
    file(GLOB _lmflow_python_audio_plugin_sources CONFIGURE_DEPENDS
         "${LMFLOW_SRC}/cpp/kernels/audio/*.cc")
    file(GLOB _lmflow_python_video_plugin_sources CONFIGURE_DEPENDS
         "${LMFLOW_SRC}/cpp/kernels/video/*.cc")

    function(_lmflow_add_python_ffmpeg_plugin target entry)
      add_library(${target} MODULE "${entry}" ${ARGN})
      set_target_properties(${target} PROPERTIES
        PREFIX "lib"
        OUTPUT_NAME "${target}"
        POSITION_INDEPENDENT_CODE ON
        LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python/kernels"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/python/kernels")
      if(WIN32)
        set_property(TARGET ${target} PROPERTY PREFIX "")
      endif()
      target_compile_features(${target} PRIVATE cxx_std_17)
      target_compile_definitions(${target} PRIVATE
        LMFLOW_KERNEL_PLUGIN=1 LMFLOW_FFMPEG_RUNTIME_LOADER=1)
      target_include_directories(${target} PRIVATE
        "${LMFLOW_SRC}/include"
        "${LMFLOW_SRC}/cpp/plugins"
        "${LMFLOW_SRC}/cpp/kernels"
        "${LMFLOW_ROOT}/third_party/stb"
        ${LMFLOW_FFMPEG_INCLUDE_DIRS})
      target_compile_options(${target} PRIVATE ${LMFLOW_FFMPEG_CFLAGS_OTHER})
      target_link_libraries(${target} PRIVATE lmflow::core ${CMAKE_DL_LIBS})
      if(APPLE)
        set_property(TARGET ${target} PROPERTY SUFFIX ".dylib")
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH "@loader_path/..")
      elseif(UNIX)
        set_property(TARGET ${target} PROPERTY INSTALL_RPATH "$ORIGIN/..")
        set_property(TARGET ${target} PROPERTY BUILD_RPATH_USE_ORIGIN TRUE)
      endif()
    endfunction()

    set(_lmflow_ffmpeg_runtime_sources
      "${LMFLOW_SRC}/cpp/plugins/ffmpeg_runtime.cc")
    if(NOT WIN32)
      list(APPEND _lmflow_ffmpeg_runtime_sources
        "${LMFLOW_SRC}/cpp/plugins/ffmpeg_runtime_elf.cc"
        "${LMFLOW_SRC}/cpp/plugins/ffmpeg_runtime_ld_cache.cc")
    endif()

    _lmflow_add_python_ffmpeg_plugin(lmflow_ffmpeg_audio_plugin
      "${LMFLOW_SRC}/cpp/plugins/ffmpeg_audio.cc"
      ${_lmflow_ffmpeg_runtime_sources}
      ${_lmflow_python_audio_plugin_sources})
    _lmflow_add_python_ffmpeg_plugin(lmflow_ffmpeg_video_plugin
      "${LMFLOW_SRC}/cpp/plugins/ffmpeg_video.cc"
      ${_lmflow_ffmpeg_runtime_sources}
      ${_lmflow_python_video_plugin_sources})
  endif()

  add_library(lmflow_complete SHARED "${LMFLOW_ROOT}/cmake/lmflow_link.cc")
  set_target_properties(lmflow_complete PROPERTIES
    OUTPUT_NAME lmflow)
  target_include_directories(lmflow_complete PUBLIC
    "$<BUILD_INTERFACE:${LMFLOW_SRC}/include>"
    "$<INSTALL_INTERFACE:include>")
  add_dependencies(lmflow_complete flow_engine)
  _lmflow_whole_archive(lmflow_complete lmflow_core_static)
  _lmflow_add_windows_exports(lmflow_complete)
  if(LMFLOW_BUILD_PYTHON)
    # Python wheels link and package lmflow_core_shared, not lmflow_complete.
    set_target_properties(lmflow_complete PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endif()
else()
  add_library(lmflow_core INTERFACE)
  target_link_libraries(lmflow_core INTERFACE lmflow_core_static)
  add_library(lmflow::core ALIAS lmflow_core)

  add_library(lmflow_complete INTERFACE)
  target_link_libraries(lmflow_complete INTERFACE lmflow_core_static)
endif()

add_library(lmflow::lmflow ALIAS lmflow_complete)

if(LMFLOW_BUILD_CLI)
  # The CLI is a separate crate with its own target directory: linking the bundled
  # kernel archive changes its Rust link inputs and must not affect the pure core.
  set(_lmflow_cli_target_dir "${LMFLOW_SRC}/cli/target")
  if(LMFLOW_RUST_TARGET)
    set(_lmflow_cli_profile_dir "${_lmflow_cli_target_dir}/${LMFLOW_RUST_TARGET}")
  else()
    set(_lmflow_cli_profile_dir "${_lmflow_cli_target_dir}")
  endif()
  set(_lmflow_cli_binary
      "${_lmflow_cli_profile_dir}/$<IF:${_lmflow_optimized},release,debug>/lmflow${CMAKE_EXECUTABLE_SUFFIX}")
  set(_lmflow_cli_env "CARGO_TARGET_DIR=${_lmflow_cli_target_dir}")
  set(_lmflow_cli_byproducts "${_lmflow_cli_binary}")
  if(WIN32)
    # Plugins built on Windows import the host C ABI from lmflow.exe.
    set(_lmflow_cli_import_lib
        "${_lmflow_cli_profile_dir}/$<IF:${_lmflow_optimized},release,debug>/lmflow_cli.lib")
    list(APPEND _lmflow_cli_env "LMFLOW_CLI_IMPORT_LIB=${_lmflow_cli_import_lib}")
    list(APPEND _lmflow_cli_byproducts "${_lmflow_cli_import_lib}")
  endif()
  add_custom_target(lmflow_cli ALL
    BYPRODUCTS ${_lmflow_cli_byproducts}
    COMMAND ${CMAKE_COMMAND} -E env ${_lmflow_cli_env}
            ${CARGO} build "$<${_lmflow_optimized}:--release>"
            ${_lmflow_rust_target_args} --bin lmflow
    WORKING_DIRECTORY "${LMFLOW_SRC}/cli"
    COMMENT "cargo build ($<IF:${_lmflow_optimized},release,dev> profile) — lmflow CLI"
    COMMAND_EXPAND_LISTS VERBATIM USES_TERMINAL)
endif()
if(LMFLOW_BUILD_CLI)
  # Compile the existing kernel implementations with deferred registration. The
  # plugin resolves lmflow_* from the host executable instead of linking a second
  # copy of the engine. Build-tree output sits beside the CLI so its default
  # executable-adjacent kernels/ discovery works without environment setup.
  function(_lmflow_add_kernel_plugin target entry use_ffmpeg)
    add_library(${target} MODULE "${entry}" ${ARGN})
    # The output directory is shared with the separately built CLI and may have
    # been removed by a clean or by switching build modes. Recreate it before
    # linking so plugin builds are self-contained.
    add_custom_command(TARGET ${target} PRE_LINK
      COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:${target}>"
      VERBATIM)
    set_target_properties(${target} PROPERTIES
      OUTPUT_NAME "${target}"
      PREFIX "lib"
      POSITION_INDEPENDENT_CODE ON
      LIBRARY_OUTPUT_DIRECTORY
        "${_lmflow_cli_profile_dir}/$<IF:${_lmflow_optimized},release,debug>/kernels"
      RUNTIME_OUTPUT_DIRECTORY
        "${_lmflow_cli_profile_dir}/$<IF:${_lmflow_optimized},release,debug>/kernels")
    target_compile_features(${target} PRIVATE cxx_std_17)
    target_compile_definitions(${target} PRIVATE LMFLOW_KERNEL_PLUGIN=1)
    target_include_directories(${target} PRIVATE
      "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels"
      "${LMFLOW_ROOT}/third_party/stb")
    if(use_ffmpeg)
      target_link_libraries(${target} PRIVATE lmflow_ffmpeg_libs)
    endif()
    add_dependencies(${target} lmflow_cli)
    if(WIN32)
      target_link_libraries(${target} PRIVATE "${_lmflow_cli_import_lib}")
    elseif(APPLE)
      target_link_options(${target} PRIVATE "-Wl,-undefined,dynamic_lookup")
      set_property(TARGET ${target} APPEND PROPERTY SUFFIX ".dylib")
    elseif(use_ffmpeg AND LMFLOW_FFMPEG_LIBRARY_DIRS)
      set_target_properties(${target} PROPERTIES
        INSTALL_RPATH "${LMFLOW_FFMPEG_LIBRARY_DIRS}")
    endif()
  endfunction()

  _lmflow_add_kernel_plugin(lmflow_cpp_plugin
    "${LMFLOW_SRC}/cpp/plugins/bundled.cc" FALSE
    ${_lmflow_base_kernel_sources})

  if(_lmflow_build_cli_ffmpeg_plugins)
    file(GLOB _lmflow_audio_plugin_sources CONFIGURE_DEPENDS
         "${LMFLOW_SRC}/cpp/kernels/audio/*.cc")
    file(GLOB _lmflow_video_plugin_sources CONFIGURE_DEPENDS
         "${LMFLOW_SRC}/cpp/kernels/video/*.cc")
    _lmflow_add_kernel_plugin(lmflow_audio_plugin
      "${LMFLOW_SRC}/cpp/plugins/ffmpeg_audio.cc" TRUE
      ${_lmflow_audio_plugin_sources})
    _lmflow_add_kernel_plugin(lmflow_video_plugin
      "${LMFLOW_SRC}/cpp/plugins/ffmpeg_video.cc" TRUE
      ${_lmflow_video_plugin_sources})
  endif()
endif()

# Out-of-tree plugin helper interface: resolves lmflow_* from the host runtime
# instead of linking a second copy of the Rust core.
if(NOT WIN32 OR LMFLOW_BUILD_CLI OR LMFLOW_BUILD_SHARED_LIBS)
  add_library(lmflow_plugin INTERFACE)
  target_compile_features(lmflow_plugin INTERFACE cxx_std_17)
  target_compile_definitions(lmflow_plugin INTERFACE LMFLOW_KERNEL_PLUGIN=1)
  target_include_directories(lmflow_plugin INTERFACE
    "$<BUILD_INTERFACE:${LMFLOW_SRC}/include>"
    "$<INSTALL_INTERFACE:include>")
  if(APPLE)
    target_link_options(lmflow_plugin INTERFACE "-Wl,-undefined,dynamic_lookup")
  elseif(WIN32)
    if(LMFLOW_BUILD_CLI)
      target_link_libraries(lmflow_plugin INTERFACE "${_lmflow_cli_import_lib}")
    elseif(LMFLOW_BUILD_SHARED_LIBS)
      target_link_libraries(lmflow_plugin INTERFACE lmflow_core_shared)
    endif()
  endif()
  if(MSVC)
    target_compile_options(lmflow_plugin INTERFACE /MD)
  endif()
  add_library(lmflow::plugin ALIAS lmflow_plugin)

  function(lmflow_add_plugin target)
    add_library(${target} MODULE ${ARGN})
    set_target_properties(${target} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    if(APPLE)
      set_target_properties(${target} PROPERTIES SUFFIX ".dylib")
    endif()
    target_link_libraries(${target} PRIVATE lmflow::plugin)
    if(WIN32 AND LMFLOW_BUILD_CLI)
      add_dependencies(${target} lmflow_cli)
    endif()
  endfunction()
endif()
