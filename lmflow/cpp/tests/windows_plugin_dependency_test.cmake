cmake_minimum_required(VERSION 3.18)

if(NOT DEFINED CLI OR NOT DEFINED PLUGIN OR NOT DEFINED DEP OR NOT DEFINED DECOY
   OR NOT DEFINED TEST_DIR)
  message(FATAL_ERROR "Windows plugin dependency test requires CLI, PLUGIN, DEP, DECOY and TEST_DIR")
endif()

set(_bin "${TEST_DIR}/bin")
set(_work "${TEST_DIR}/cwd")
set(_good "${TEST_DIR}/plugins/good")
set(_other "${TEST_DIR}/plugins/other")
file(MAKE_DIRECTORY "${_bin}" "${_work}" "${_good}" "${_other}")
file(COPY "${CLI}" DESTINATION "${_bin}")
file(COPY "${PLUGIN}" "${DEP}" DESTINATION "${_good}")
file(COPY "${PLUGIN}" DESTINATION "${_other}")
get_filename_component(_dep_name "${DEP}" NAME)
get_filename_component(_cli_name "${CLI}" NAME)
configure_file("${PLUGIN}" "${_other}/other_plugin.dll" COPYONLY)
file(COPY "${DECOY}" DESTINATION "${_other}")
file(COPY "${DECOY}" DESTINATION "${_work}")

# A same-named dependency in the process working directory must not be selected.
set(ENV{LMFLOW_KERNEL_PATH} "${_good}")
execute_process(
  COMMAND "${_bin}/${_cli_name}" kernels --json
  WORKING_DIRECTORY "${_work}"
  RESULT_VARIABLE _good_result
  OUTPUT_VARIABLE _good_out
  ERROR_VARIABLE _good_err)
if(NOT _good_result EQUAL 0)
  message(FATAL_ERROR "private dependency was not loaded beside the plugin: ${_good_out}
${_good_err}")
endif()

# Execute a kernel from the plugin so the selected dependency is observed, not merely loaded.
file(WRITE "${_work}/private.yaml" [=[
nodes:
  - name: private
    kernel: WindowsPrivateValue
    output_ports: [value]
  - name: sink
    kernel: FileSink
    input_ports: [value]
    options: {path: private.txt}
output_ports: [value]
]=])
execute_process(
  COMMAND "${_bin}/${_cli_name}" run "${_work}/private.yaml" --json
  WORKING_DIRECTORY "${_work}"
  RESULT_VARIABLE _run_result
  OUTPUT_VARIABLE _run_out
  ERROR_VARIABLE _run_err)
if(NOT _run_result EQUAL 0)
  message(FATAL_ERROR "private-dependency kernel failed to run: ${_run_out}
${_run_err}")
endif()
file(READ "${_work}/private.txt" _private_value)
if(NOT _private_value STREQUAL "37\n")
  message(FATAL_ERROR "private-dependency kernel selected the wrong DLL: '${_private_value}'")
endif()

# Two loaded plugin directories must not share a private dependency basename.
set(ENV{LMFLOW_KERNEL_PATH} "${_good};${_other}")
execute_process(
  COMMAND "${_bin}/${_cli_name}" kernels --json
  WORKING_DIRECTORY "${_work}"
  RESULT_VARIABLE _collision_result
  OUTPUT_VARIABLE _collision_out
  ERROR_VARIABLE _collision_err)
if(_collision_result EQUAL 0)
  message(FATAL_ERROR "ambiguous private DLL basenames were accepted: ${_collision_out}")
endif()
string(FIND "${_collision_out}${_collision_err}" "private DLL basename" _collision_match)
if(_collision_match EQUAL -1)
  message(FATAL_ERROR "missing private-DLL collision diagnostic: ${_collision_out}
${_collision_err}")
endif()
string(FIND "${_collision_out}${_collision_err}" "${_dep_name}" _dep_match)
if(_dep_match EQUAL -1)
  message(FATAL_ERROR "collision diagnostic did not name ${_dep_name}: ${_collision_out}
${_collision_err}")
endif()
