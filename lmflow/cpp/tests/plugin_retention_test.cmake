cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED PLUGIN OR NOT DEFINED PARTIAL_PLUGIN OR NOT DEFINED CARGO
   OR NOT DEFINED MANIFEST OR NOT DEFINED TARGET_DIR OR NOT DEFINED TEST_DIR)
  message(FATAL_ERROR "plugin retention test requires fixture and cargo paths")
endif()

file(REMOVE_RECURSE "${TEST_DIR}")
file(MAKE_DIRECTORY "${TEST_DIR}")
get_filename_component(_plugin_name "${PLUGIN}" NAME)
get_filename_component(_partial_name "${PARTIAL_PLUGIN}" NAME)
# Load the successful plugin first, then the plugin that publishes one new
# kernel before failing on PluginScale.
configure_file("${PLUGIN}" "${TEST_DIR}/a_${_plugin_name}" COPYONLY)
configure_file("${PARTIAL_PLUGIN}" "${TEST_DIR}/z_${_partial_name}" COPYONLY)

set(_env "CARGO_TARGET_DIR=${TARGET_DIR}"
          "LMFLOW_PLUGIN_RETENTION_DIR=${TEST_DIR}")
if(DEFINED IMPORT_LIB)
  list(APPEND _env "LMFLOW_CLI_IMPORT_LIB=${IMPORT_LIB}")
endif()

set(_command "${CARGO}" test --manifest-path "${MANIFEST}")
if(DEFINED RUST_TARGET_ARGS AND NOT RUST_TARGET_ARGS STREQUAL "")
  list(APPEND _command ${RUST_TARGET_ARGS})
endif()
list(APPEND _command --test plugin_retention -- --nocapture)

execute_process(
  COMMAND "${CMAKE_COMMAND}" -E env ${_env} ${_command}
  WORKING_DIRECTORY "${MANIFEST_DIR}"
  RESULT_VARIABLE _result
  OUTPUT_VARIABLE _out
  ERROR_VARIABLE _err)
if(NOT _result EQUAL 0)
  message(FATAL_ERROR "plugin retention regression failed (${_result}):\n${_out}\n${_err}")
endif()
message(STATUS "plugin retention regression passed")
