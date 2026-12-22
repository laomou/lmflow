cmake_minimum_required(VERSION 3.18)
project(lmflow_jsonl_plugin VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(lmflow CONFIG REQUIRED)

lmflow_add_plugin(lmflow_jsonl_plugin src/plugin.cc)
target_include_directories(lmflow_jsonl_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

include(CTest)
if(BUILD_TESTING)
  add_executable(jsonl_kernel_test tests/jsonl_kernel_test.cc)
  target_include_directories(jsonl_kernel_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(jsonl_kernel_test PRIVATE lmflow::core_static)
  add_test(NAME jsonl_kernel_test COMMAND jsonl_kernel_test)

  if(TARGET lmflow::cli)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(
        NAME jsonl_cli_smoke
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
                "$<TARGET_FILE:lmflow::cli>"
                "$<TARGET_FILE_DIR:lmflow_jsonl_plugin>"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/pipeline.yaml"
      )
    endif()
  endif()
endif()
