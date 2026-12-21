cmake_minimum_required(VERSION 3.18)
project(lmflow_sdk_consumer LANGUAGES CXX)

find_package(lmflow REQUIRED)

add_executable(sdk_raii_smoke main.cc)
target_compile_features(sdk_raii_smoke PRIVATE cxx_std_17)
target_link_libraries(sdk_raii_smoke PRIVATE lmflow::kernels)

if(TARGET lmflow::plugin)
  lmflow_add_plugin(sdk_plugin_smoke plugin_smoke.cc)
  set_target_properties(sdk_plugin_smoke PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/plugins"
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/plugins")
endif()
