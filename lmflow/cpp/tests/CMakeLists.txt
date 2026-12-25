# cpp/tests —— C++ 测试。由根 CMakeLists add_subdirectory 进来。

# ---- Header-only kernel API tests ----
# flow.hpp 的 Kernel/Packet/Context/Contract 糖层测试:纯头,不链引擎。
add_executable(flow_hpp_test flow_hpp_test.cc)
target_include_directories(flow_hpp_test PRIVATE "${LMFLOW_SRC}/include")
add_test(NAME flow_hpp_test COMMAND flow_hpp_test)

# Registration must not read optional callbacks beyond an older host's struct_size.
add_executable(plugin_api_test plugin_api_test.cc)
target_include_directories(plugin_api_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(plugin_api_test PRIVATE lmflow::kernels)
add_dependencies(plugin_api_test flow_engine)
add_test(NAME plugin_api_test COMMAND plugin_api_test)

# buffer_util.hpp 的 F16 软件转换测试:同样纯头、不链引擎(只用 inline 函数)。
# 期望值是硬编码的 IEEE 754 位模式,不依赖 `_Float16` —— 故在 MSVC / arm64 上同样有效。
add_executable(buffer_util_test buffer_util_test.cc)
target_include_directories(buffer_util_test
  PRIVATE "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels")
add_test(NAME buffer_util_test COMMAND buffer_util_test)

# ---- Engine-linked C ABI tests ----
# 链接完整产物后，bundled C++ kernels 应靠静态注册自动可用，宿主不调用任何注册函数。
add_executable(auto_register_test auto_register_test.cc)
target_include_directories(auto_register_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(auto_register_test PRIVATE lmflow::kernels)
add_dependencies(auto_register_test flow_engine)
add_test(NAME auto_register_test COMMAND auto_register_test)

add_executable(compute_scalar_graph_test compute_scalar_graph_test.cc)
target_include_directories(compute_scalar_graph_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(compute_scalar_graph_test PRIVATE lmflow::kernels)
add_dependencies(compute_scalar_graph_test flow_engine)
add_test(NAME compute_scalar_graph_test COMMAND compute_scalar_graph_test)

add_executable(invert_graph_test invert_graph_test.cc)
target_include_directories(invert_graph_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(invert_graph_test PRIVATE lmflow::kernels)
add_dependencies(invert_graph_test flow_engine)
add_test(NAME invert_graph_test COMMAND invert_graph_test)

add_executable(numeric_boundary_test
  numeric_boundary_test.cc
  "${LMFLOW_SRC}/cpp/tests/kernels/feedback_add.cc"
  "${LMFLOW_SRC}/cpp/tests/kernels/batch_sum.cc"
  "${LMFLOW_SRC}/cpp/tests/kernels/stringify.cc")
target_include_directories(numeric_boundary_test PRIVATE
  "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels")
target_link_libraries(numeric_boundary_test PRIVATE lmflow::kernels)
add_dependencies(numeric_boundary_test flow_engine)
add_test(NAME numeric_boundary_test COMMAND numeric_boundary_test)

# Deterministic output-allocation failure injection for the buffer kernels.  Compile
# the kernel sources into this test only, replacing lmflow_packet_new_buffer with a
# stub; link lmflow::core so the bundled kernel archive is not pulled in twice.
add_executable(buffer_allocation_failure_test
  buffer_allocation_failure_test.cc
  "${LMFLOW_SRC}/cpp/kernels/cast.cc"
  "${LMFLOW_SRC}/cpp/kernels/affine.cc"
  "${LMFLOW_SRC}/cpp/kernels/clamp.cc")
target_include_directories(buffer_allocation_failure_test PRIVATE
  "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels")
target_compile_definitions(buffer_allocation_failure_test PRIVATE
  lmflow_packet_new_buffer=lmflow_test_new_buffer)
target_link_libraries(buffer_allocation_failure_test PRIVATE lmflow::core)
add_dependencies(buffer_allocation_failure_test flow_engine)
add_test(NAME buffer_allocation_failure_test COMMAND buffer_allocation_failure_test)

# ---- C++ RAII host API tests ----
add_executable(host_raii_test host_raii_test.cc)
target_include_directories(host_raii_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(host_raii_test PRIVATE lmflow::kernels)
add_dependencies(host_raii_test flow_engine)
add_test(NAME host_raii_test COMMAND host_raii_test)

add_executable(scheduler_test scheduler_test.cc)
target_include_directories(scheduler_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(scheduler_test PRIVATE lmflow::kernels)
add_dependencies(scheduler_test flow_engine)
add_test(NAME scheduler_test COMMAND scheduler_test)

add_executable(packet_transfer_test packet_transfer_test.cc)
target_include_directories(packet_transfer_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(packet_transfer_test PRIVATE lmflow::kernels)
add_dependencies(packet_transfer_test flow_engine)
add_test(NAME packet_transfer_test COMMAND packet_transfer_test)

# Rust-native Mat through the C ABI and C++ RAII wrapper.
add_executable(mat_test mat_test.cc)
target_include_directories(mat_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(mat_test PRIVATE lmflow::kernels)
add_dependencies(mat_test flow_engine)
add_test(NAME mat_test COMMAND mat_test)

add_executable(gpu_buffer_test gpu_buffer_test.cc)
target_include_directories(gpu_buffer_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(gpu_buffer_test PRIVATE lmflow::kernels)
add_dependencies(gpu_buffer_test flow_engine)
add_test(NAME gpu_buffer_test COMMAND gpu_buffer_test)

# ---- Real-DSO plugin staging/rollback tests ----
# These fixtures exercise the production ABI v3 plugin / v6 core staging contract and the process-lifetime
# library policy without depending on CLI discovery.
set(_plugin_tx_fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/plugin_tx_fixtures")
file(MAKE_DIRECTORY "${_plugin_tx_fixture_dir}")

function(lmflow_add_plugin_tx_fixture target source)
  add_library(${target} MODULE "${source}")
  set_target_properties(${target} PROPERTIES
    PREFIX ""
    OUTPUT_NAME "${target}"
    LIBRARY_OUTPUT_DIRECTORY "${_plugin_tx_fixture_dir}"
    RUNTIME_OUTPUT_DIRECTORY "${_plugin_tx_fixture_dir}")
  target_include_directories(${target} PRIVATE "${LMFLOW_SRC}/include")
  if(APPLE)
    set_property(TARGET ${target} APPEND PROPERTY SUFFIX ".dylib")
  endif()
endfunction()

lmflow_add_plugin_tx_fixture(lmflow_plugin_tx_valid
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_tx_valid.cc")
lmflow_add_plugin_tx_fixture(lmflow_plugin_tx_valid_b
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_tx_valid.cc")
target_compile_definitions(lmflow_plugin_tx_valid_b PRIVATE
  LMFLOW_TX_PLUGIN_KERNEL_NAME="PluginTxValidB"
  LMFLOW_TX_PLUGIN_TYPE_NAME="lmflow.test.plugin.tx_valid_b_type")
lmflow_add_plugin_tx_fixture(lmflow_plugin_tx_valid_c
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_tx_valid.cc")
target_compile_definitions(lmflow_plugin_tx_valid_c PRIVATE
  LMFLOW_TX_PLUGIN_KERNEL_NAME="PluginTxValidC"
  LMFLOW_TX_PLUGIN_TYPE_NAME="lmflow.test.plugin.tx_valid_c_type")
lmflow_add_plugin_tx_fixture(lmflow_plugin_partial_fail
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_partial_fail.cc")
lmflow_add_plugin_tx_fixture(lmflow_plugin_core_mismatch
  "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_core_mismatch.cc")
add_executable(live_options_test live_options_test.cc)
target_include_directories(live_options_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(live_options_test PRIVATE lmflow::kernels ${CMAKE_DL_LIBS})
add_dependencies(live_options_test flow_engine)
if(NOT WIN32 AND NOT ANDROID)
  lmflow_add_plugin_tx_fixture(lmflow_plugin_live_options
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_live_options.cc")
  set_target_properties(live_options_test PROPERTIES ENABLE_EXPORTS TRUE)
  add_dependencies(live_options_test lmflow_plugin_live_options)
  if(APPLE)
    target_link_options(lmflow_plugin_live_options PRIVATE "-Wl,-undefined,dynamic_lookup")
  endif()
  add_test(NAME live_options_test
    COMMAND live_options_test "$<TARGET_FILE:lmflow_plugin_live_options>")
  set_tests_properties(live_options_test PROPERTIES LABELS "plugins")
else()
  add_test(NAME live_options_test COMMAND live_options_test)
endif()

add_executable(plugin_batch_test plugin_batch_test.cc)
target_include_directories(plugin_batch_test PRIVATE "${LMFLOW_SRC}/include")
target_link_libraries(plugin_batch_test PRIVATE lmflow::core ${CMAKE_DL_LIBS})
add_dependencies(plugin_batch_test flow_engine)
add_test(NAME plugin_batch_rollback_recovery
  COMMAND plugin_batch_test
          "$<TARGET_FILE:lmflow_plugin_tx_valid>"
          "$<TARGET_FILE:lmflow_plugin_tx_valid_b>"
          "$<TARGET_FILE:lmflow_plugin_partial_fail>"
          "$<TARGET_FILE:lmflow_plugin_core_mismatch>")
set_tests_properties(plugin_batch_rollback_recovery PROPERTIES LABELS "plugins")

# Compile the same native loader used by the Python extension, then run each scenario in a
# separate process because loader attempt/loaded state is intentionally process-global.
add_executable(python_plugin_loader_test
  python_plugin_loader_test.cc
  "${LMFLOW_SRC}/python/src/kernel_plugin.cc")
target_include_directories(python_plugin_loader_test PRIVATE "${LMFLOW_SRC}")
target_link_libraries(python_plugin_loader_test PRIVATE lmflow::core ${CMAKE_DL_LIBS})
add_dependencies(python_plugin_loader_test flow_engine)
set(_python_loader_fixture_args
  "$<TARGET_FILE:lmflow_plugin_tx_valid>"
  "$<TARGET_FILE:lmflow_plugin_tx_valid_b>"
  "$<TARGET_FILE:lmflow_plugin_tx_valid_c>"
  "$<TARGET_FILE:lmflow_plugin_partial_fail>"
  "$<TARGET_FILE:lmflow_plugin_core_mismatch>")
add_test(NAME python_plugin_loader_success
  COMMAND python_plugin_loader_test success ${_python_loader_fixture_args})
add_test(NAME python_plugin_loader_required_failure
  COMMAND python_plugin_loader_test required_failure ${_python_loader_fixture_args})
add_test(NAME python_plugin_loader_core_abi_mismatch
  COMMAND python_plugin_loader_test core_abi_mismatch ${_python_loader_fixture_args})
add_test(NAME python_plugin_loader_load_plugin_success
  COMMAND python_plugin_loader_test load_plugin_success ${_python_loader_fixture_args})
add_test(NAME python_plugin_loader_load_plugin_errors
  COMMAND python_plugin_loader_test load_plugin_errors ${_python_loader_fixture_args})
if(NOT WIN32)
  add_test(NAME python_plugin_loader_optional_failure
    COMMAND python_plugin_loader_test optional_failure ${_python_loader_fixture_args})
endif()
set(_python_loader_tests
  python_plugin_loader_success
  python_plugin_loader_required_failure
  python_plugin_loader_core_abi_mismatch
  python_plugin_loader_load_plugin_success
  python_plugin_loader_load_plugin_errors)
if(NOT WIN32)
  list(APPEND _python_loader_tests python_plugin_loader_optional_failure)
  if(LMFLOW_BUILD_SHARED_LIBS AND TARGET lmflow::plugin)
    lmflow_add_plugin(lmflow_plugin_unresolved_smoke
      "${CMAKE_CURRENT_SOURCE_DIR}/sdk_consumer/plugin_smoke.cc")
    set_target_properties(lmflow_plugin_unresolved_smoke PROPERTIES
      LIBRARY_OUTPUT_DIRECTORY "${_plugin_tx_fixture_dir}"
      RUNTIME_OUTPUT_DIRECTORY "${_plugin_tx_fixture_dir}")
    add_test(NAME python_plugin_loader_unresolved_core
      COMMAND python_plugin_loader_test load_plugin_unresolved_core
              ${_python_loader_fixture_args}
              "$<TARGET_FILE:lmflow_plugin_unresolved_smoke>")
    list(APPEND _python_loader_tests python_plugin_loader_unresolved_core)
  endif()
endif()
set_tests_properties(${_python_loader_tests} PROPERTIES LABELS "plugins;python")

if(LMFLOW_BUILD_CLI)
  configure_file("${LMFLOW_ROOT}/lmflow/examples/cli/task.yaml"
      "${CMAKE_CURRENT_BINARY_DIR}/cli_example/task.yaml" COPYONLY)
  configure_file("${LMFLOW_ROOT}/lmflow/examples/cli/input.txt"
      "${CMAKE_CURRENT_BINARY_DIR}/cli_example/input.txt" COPYONLY)
  add_test(NAME lmflow_cli_smoke
      COMMAND "${CMAKE_COMMAND}"
              "-DCLI=${_lmflow_cli_binary}"
              "-DPLUGIN_MODE=ON"
              "-DEXAMPLE_DIR=${CMAKE_CURRENT_BINARY_DIR}/cli_example"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/cli_smoke.cmake")
  set_tests_properties(lmflow_cli_smoke PROPERTIES LABELS "cli")

  # Out-of-tree kernel plugins: build fixtures that resolve the host C ABI at
  # runtime, then exercise the real CLI discovery/loading path.
  set(_plugin_fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/plugin_fixtures")
  file(MAKE_DIRECTORY "${_plugin_fixture_dir}")

  add_library(lmflow_plugin_fixture MODULE
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_fixture.cc"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_extra.cc")
  set_target_properties(lmflow_plugin_fixture PROPERTIES
    PREFIX ""
    OUTPUT_NAME "lmflow_plugin_fixture"
    LIBRARY_OUTPUT_DIRECTORY "${_plugin_fixture_dir}"
    RUNTIME_OUTPUT_DIRECTORY "${_plugin_fixture_dir}")
  target_include_directories(lmflow_plugin_fixture PRIVATE "${LMFLOW_SRC}/include")
  add_dependencies(lmflow_plugin_fixture lmflow_cli)
  if(WIN32)
    target_link_libraries(lmflow_plugin_fixture PRIVATE "${_lmflow_cli_import_lib}")
  elseif(APPLE)
    target_link_options(lmflow_plugin_fixture PRIVATE
      "-Wl,-undefined,dynamic_lookup")
  endif()

  # A second independent DSO must get its own registration state. This catches
  # ELF symbol interposition between plugins built from the same inline header.
  add_library(lmflow_plugin_other MODULE
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_other.cc")
  set_target_properties(lmflow_plugin_other PROPERTIES
    PREFIX ""
    OUTPUT_NAME "lmflow_plugin_other"
    LIBRARY_OUTPUT_DIRECTORY "${_plugin_fixture_dir}"
    RUNTIME_OUTPUT_DIRECTORY "${_plugin_fixture_dir}")
  target_include_directories(lmflow_plugin_other PRIVATE "${LMFLOW_SRC}/include")
  add_dependencies(lmflow_plugin_other lmflow_cli)
  if(WIN32)
    target_link_libraries(lmflow_plugin_other PRIVATE "${_lmflow_cli_import_lib}")
  elseif(APPLE)
    target_link_options(lmflow_plugin_other PRIVATE
      "-Wl,-undefined,dynamic_lookup")
  endif()

  add_library(lmflow_plugin_abi_mismatch MODULE
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_abi_mismatch.cc")
  set_target_properties(lmflow_plugin_abi_mismatch PROPERTIES
    PREFIX ""
    OUTPUT_NAME "lmflow_plugin_abi_mismatch"
    LIBRARY_OUTPUT_DIRECTORY "${_plugin_fixture_dir}"
    RUNTIME_OUTPUT_DIRECTORY "${_plugin_fixture_dir}")
  target_include_directories(lmflow_plugin_abi_mismatch PRIVATE "${LMFLOW_SRC}/include")

  add_library(lmflow_plugin_cli_core_mismatch MODULE
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_core_mismatch.cc")
  set_target_properties(lmflow_plugin_cli_core_mismatch PROPERTIES
    PREFIX ""
    OUTPUT_NAME "lmflow_plugin_cli_core_mismatch"
    LIBRARY_OUTPUT_DIRECTORY "${_plugin_fixture_dir}"
    RUNTIME_OUTPUT_DIRECTORY "${_plugin_fixture_dir}")
  target_include_directories(lmflow_plugin_cli_core_mismatch PRIVATE "${LMFLOW_SRC}/include")

  add_library(lmflow_plugin_missing_symbol MODULE
    "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_missing_symbol.cc")
  set_target_properties(lmflow_plugin_missing_symbol PROPERTIES
    PREFIX ""
    OUTPUT_NAME "lmflow_plugin_missing_symbol"
    LIBRARY_OUTPUT_DIRECTORY "${_plugin_fixture_dir}"
    RUNTIME_OUTPUT_DIRECTORY "${_plugin_fixture_dir}"
    WINDOWS_EXPORT_ALL_SYMBOLS ON)

  # CMake emits .so for MODULE targets on macOS by default, but the CLI scans
  # the native dylib suffix. Keep fixture names consistent with host discovery.
  if(APPLE)
    set_property(TARGET lmflow_plugin_fixture lmflow_plugin_other
                 lmflow_plugin_abi_mismatch lmflow_plugin_cli_core_mismatch
                 lmflow_plugin_missing_symbol APPEND PROPERTY SUFFIX ".dylib")
  endif()

  if(WIN32)
    set(_windows_plugin_fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/windows_plugin_fixtures")
    file(MAKE_DIRECTORY "${_windows_plugin_fixture_dir}/private"
                     "${_windows_plugin_fixture_dir}/decoy")

    add_library(lmflow_plugin_windows_dep SHARED
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/windows_private_dep.cc")
    set_target_properties(lmflow_plugin_windows_dep PROPERTIES
      PREFIX ""
      OUTPUT_NAME "lmflow_plugin_windows_dep"
      RUNTIME_OUTPUT_DIRECTORY "${_windows_plugin_fixture_dir}/private"
      ARCHIVE_OUTPUT_DIRECTORY "${_windows_plugin_fixture_dir}/dep-lib")
    target_include_directories(lmflow_plugin_windows_dep PRIVATE "${LMFLOW_SRC}/include")

    add_library(lmflow_plugin_windows_dep_decoy SHARED
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/windows_private_dep.cc")
    target_compile_definitions(lmflow_plugin_windows_dep_decoy PRIVATE
      LMFLOW_WINDOWS_DEP_VALUE=99)
    set_target_properties(lmflow_plugin_windows_dep_decoy PROPERTIES
      PREFIX ""
      OUTPUT_NAME "lmflow_plugin_windows_dep"
      RUNTIME_OUTPUT_DIRECTORY "${_windows_plugin_fixture_dir}/decoy"
      ARCHIVE_OUTPUT_DIRECTORY "${_windows_plugin_fixture_dir}/decoy-lib")
    target_include_directories(lmflow_plugin_windows_dep_decoy PRIVATE "${LMFLOW_SRC}/include")

    add_library(lmflow_plugin_windows_private MODULE
      "${CMAKE_CURRENT_SOURCE_DIR}/kernels/plugin_windows_private.cc")
    target_link_libraries(lmflow_plugin_windows_private PRIVATE lmflow_plugin_windows_dep)
    add_dependencies(lmflow_plugin_windows_private lmflow_cli)
    target_link_libraries(lmflow_plugin_windows_private PRIVATE "${_lmflow_cli_import_lib}")
    set_target_properties(lmflow_plugin_windows_private PROPERTIES
      PREFIX ""
      OUTPUT_NAME "lmflow_plugin_windows_private"
      RUNTIME_OUTPUT_DIRECTORY "${_windows_plugin_fixture_dir}/private"
      LIBRARY_OUTPUT_DIRECTORY "${_windows_plugin_fixture_dir}/private")
    target_include_directories(lmflow_plugin_windows_private PRIVATE "${LMFLOW_SRC}/include")

    add_test(NAME windows_plugin_private_dependency
      COMMAND "${CMAKE_COMMAND}"
              "-DCLI=${_lmflow_cli_binary}"
              "-DPLUGIN=$<TARGET_FILE:lmflow_plugin_windows_private>"
              "-DDEP=$<TARGET_FILE:lmflow_plugin_windows_dep>"
              "-DDECOY=$<TARGET_FILE:lmflow_plugin_windows_dep_decoy>"
              "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/windows_plugin_dependency_test"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/windows_plugin_dependency_test.cmake")
    set_tests_properties(windows_plugin_private_dependency PROPERTIES LABELS "cli;plugins;windows")
  endif()

  add_test(NAME kernel_plugin_cli
    COMMAND "${CMAKE_COMMAND}"
            "-DCLI=${_lmflow_cli_binary}"
            "-DPLUGIN=$<TARGET_FILE:lmflow_plugin_fixture>"
            "-DOTHER_PLUGIN=$<TARGET_FILE:lmflow_plugin_other>"
            "-DMISMATCH_PLUGIN=$<TARGET_FILE:lmflow_plugin_abi_mismatch>"
            "-DMISSING_SYMBOL_PLUGIN=$<TARGET_FILE:lmflow_plugin_missing_symbol>"
            "-DCORE_MISMATCH_PLUGIN=$<TARGET_FILE:lmflow_plugin_cli_core_mismatch>"
            "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/plugin_cli_test"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/plugin_cli_test.cmake")
  set_tests_properties(kernel_plugin_cli PROPERTIES LABELS "cli;plugins")
endif()

# Image I/O kernels through the real Graph/Kernel path, including Block composition.
add_executable(image_io_graph_test image_io_graph_test.cc)
target_include_directories(image_io_graph_test PRIVATE
  "${LMFLOW_SRC}/include" "${LMFLOW_ROOT}/third_party/stb")
target_link_libraries(image_io_graph_test PRIVATE lmflow::kernels)
add_dependencies(image_io_graph_test flow_engine)
add_test(NAME image_io_graph_test COMMAND image_io_graph_test)

# Optional FFmpeg audio/video kernels: exercise real encode/decode graphs without
# requiring the ffmpeg executable or external media fixtures.
if(_lmflow_build_cli_ffmpeg_plugins)
  # Plugin mode keeps the wrappers out of the static archive. Compile them once
  # into an OBJECT library so both codec test executables preserve static kernel
  # registration without compiling every FFmpeg kernel source twice.
  file(GLOB _ffmpeg_test_sources CONFIGURE_DEPENDS
       "${LMFLOW_SRC}/cpp/kernels/audio/*.cc"
       "${LMFLOW_SRC}/cpp/kernels/video/*.cc")
  add_library(lmflow_ffmpeg_test_kernels OBJECT
    ${_ffmpeg_test_sources}
    "${LMFLOW_SRC}/cpp/kernels/gpu_buffer_host.cc"
    "${LMFLOW_SRC}/cpp/abi_assert.cc")
  target_include_directories(lmflow_ffmpeg_test_kernels PRIVATE
    "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels")
  target_link_libraries(lmflow_ffmpeg_test_kernels PRIVATE lmflow_ffmpeg_libs)

  add_executable(ffmpeg_graph_test
    ffmpeg_graph_test.cc
    $<TARGET_OBJECTS:lmflow_ffmpeg_test_kernels>)
  target_include_directories(ffmpeg_graph_test PRIVATE
    "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels")
  target_link_libraries(ffmpeg_graph_test PRIVATE lmflow::core lmflow_ffmpeg_libs)
  add_dependencies(ffmpeg_graph_test flow_engine)
  add_test(NAME ffmpeg_graph_test COMMAND ffmpeg_graph_test)
  set_tests_properties(ffmpeg_graph_test PROPERTIES LABELS "ffmpeg")

  add_executable(ffmpeg_fuzz_corpus_test
    ffmpeg_fuzz_corpus_test.cc
    $<TARGET_OBJECTS:lmflow_ffmpeg_test_kernels>)
  target_include_directories(ffmpeg_fuzz_corpus_test PRIVATE
    "${LMFLOW_SRC}/include" "${LMFLOW_SRC}/cpp/kernels")
  target_link_libraries(ffmpeg_fuzz_corpus_test PRIVATE lmflow::core lmflow_ffmpeg_libs)
  add_dependencies(ffmpeg_fuzz_corpus_test flow_engine)
  add_test(NAME ffmpeg_fuzz_corpus_test COMMAND ffmpeg_fuzz_corpus_test)
  set_tests_properties(ffmpeg_fuzz_corpus_test PROPERTIES LABELS "ffmpeg;fuzz")
  if(WIN32 AND LMFLOW_FFMPEG_BIN_DIR AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
    set_tests_properties(ffmpeg_graph_test ffmpeg_fuzz_corpus_test PROPERTIES
      ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${LMFLOW_FFMPEG_BIN_DIR}")
  endif()

  if(_lmflow_build_cli_ffmpeg_plugins)
    set(_ffmpeg_fixture_dir "${CMAKE_CURRENT_BINARY_DIR}/ffmpeg_plugin_media")
    add_test(NAME ffmpeg_plugin_fixture
      COMMAND ffmpeg_graph_test --fixture-wav
              "${_ffmpeg_fixture_dir}/input.wav")
    set_tests_properties(ffmpeg_plugin_fixture PROPERTIES
      LABELS "ffmpeg;plugins" FIXTURES_SETUP ffmpeg_plugin_media)
    add_test(NAME ffmpeg_plugin_video_fixture
      COMMAND ffmpeg_graph_test --fixture-h264
              "${_ffmpeg_fixture_dir}/input-h264.mp4")
    set_tests_properties(ffmpeg_plugin_video_fixture PROPERTIES
      LABELS "ffmpeg;plugins" FIXTURES_SETUP ffmpeg_plugin_media)
    if(WIN32 AND LMFLOW_FFMPEG_BIN_DIR AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.22)
      set_tests_properties(ffmpeg_plugin_fixture ffmpeg_plugin_video_fixture PROPERTIES
        ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${LMFLOW_FFMPEG_BIN_DIR}")
    endif()
    add_test(NAME ffmpeg_plugin_cli
      COMMAND "${CMAKE_COMMAND}"
              "-DCLI=${_lmflow_cli_binary}"
              "-DCLI_NAME=lmflow${CMAKE_EXECUTABLE_SUFFIX}"
              "-DAUDIO_PLUGIN=$<TARGET_FILE:lmflow_audio_plugin>"
              "-DVIDEO_PLUGIN=$<TARGET_FILE:lmflow_video_plugin>"
              "-DFFMPEG_BIN_DIR=${LMFLOW_FFMPEG_BIN_DIR}"
              "-DWAV=${_ffmpeg_fixture_dir}/input.wav"
              "-DH264=${_ffmpeg_fixture_dir}/input-h264.mp4"
              "-DTEST_DIR=${CMAKE_CURRENT_BINARY_DIR}/ffmpeg_plugin_cli"
              -P "${CMAKE_CURRENT_SOURCE_DIR}/ffmpeg_plugin_cli_test.cmake")
    set_tests_properties(ffmpeg_plugin_cli PROPERTIES
      LABELS "ffmpeg;cli;plugins" FIXTURES_REQUIRED ffmpeg_plugin_media)
  endif()
endif()
