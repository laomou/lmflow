cmake_minimum_required(VERSION 3.18)
project(lmflow_record_plugin VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(lmflow CONFIG REQUIRED)

lmflow_add_plugin(lmflow_record_plugin src/plugin.cc)
target_include_directories(lmflow_record_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

add_executable(lmflow-record-diff src/diff_main.cc)
target_include_directories(lmflow-record-diff PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
target_link_libraries(lmflow-record-diff PRIVATE lmflow::core_static)

include(CTest)
if(BUILD_TESTING)
  add_executable(record_kernel_test tests/record_kernel_test.cc)
  target_include_directories(record_kernel_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(record_kernel_test PRIVATE lmflow::core_static)
  add_test(NAME record_kernel_test COMMAND record_kernel_test)

  if(TARGET lmflow::cli)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(
        NAME record_cli_smoke
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
                "$<TARGET_FILE:lmflow::cli>"
                "$<TARGET_FILE_DIR:lmflow_record_plugin>"
                "$<TARGET_FILE:lmflow-record-diff>"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/record_pipeline.yaml"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/replay_pipeline.yaml"
      )
    endif()
  endif()
endif()
