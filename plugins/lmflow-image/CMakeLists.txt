cmake_minimum_required(VERSION 3.18)
project(lmflow_image_plugin VERSION 0.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(lmflow CONFIG REQUIRED)

lmflow_add_plugin(lmflow_image_plugin src/plugin.cc)
target_include_directories(lmflow_image_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")

include(CTest)
if(BUILD_TESTING)
  add_executable(image_kernel_test tests/image_kernel_test.cc)
  target_include_directories(image_kernel_test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
  target_link_libraries(image_kernel_test PRIVATE lmflow::core_static)
  add_test(NAME image_kernel_test COMMAND image_kernel_test)

  if(TARGET lmflow::cli)
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_FOUND)
      add_test(
        NAME image_cli_smoke
        COMMAND "${Python3_EXECUTABLE}"
                "${CMAKE_CURRENT_SOURCE_DIR}/tests/cli_smoke.py"
                "$<TARGET_FILE:lmflow::cli>"
                "$<TARGET_FILE_DIR:lmflow_image_plugin>"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/pipeline.yaml"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/silhouette_postprocess.yaml"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/background_blur.yaml"
                "${CMAKE_CURRENT_SOURCE_DIR}/examples/background_replace.yaml"
      )
    endif()
  endif()
endif()
