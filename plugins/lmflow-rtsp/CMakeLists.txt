cmake_minimum_required(VERSION 3.18)
project(lmflow_rtsp_plugin VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(lmflow CONFIG REQUIRED)

lmflow_add_plugin(lmflow_rtsp_plugin src/plugin.cc)
target_include_directories(lmflow_rtsp_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
if(WIN32)
  target_link_libraries(lmflow_rtsp_plugin PRIVATE ws2_32)
endif()

include(CTest)
if(BUILD_TESTING)
  find_package(Threads REQUIRED)
  add_executable(rtsp_kernel_test tests/rtsp_kernel_test.cc)
  target_include_directories(rtsp_kernel_test PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${CMAKE_CURRENT_SOURCE_DIR}/tests")
  target_link_libraries(rtsp_kernel_test PRIVATE lmflow::core_static Threads::Threads)
  if(WIN32)
    target_link_libraries(rtsp_kernel_test PRIVATE ws2_32)
  endif()
  add_test(NAME rtsp_kernel_test COMMAND rtsp_kernel_test)

  if(TARGET lmflow::cli)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(
        NAME rtsp_cli_smoke
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
                "$<TARGET_FILE:lmflow::cli>"
                "$<TARGET_FILE_DIR:lmflow_rtsp_plugin>"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/pipeline.yaml"
      )
    endif()
  endif()
endif()
