# Runs the network that takes songs apart on the graphics card or the NPU, as
# a library that the Rust backend loads. Configure this folder alone to build
# its test.
cmake_minimum_required(VERSION 3.20)
project(mornye_parts LANGUAGES CXX)

add_library(mornye_parts SHARED parts.cpp)
target_compile_features(mornye_parts PRIVATE cxx_std_20)
target_compile_options(mornye_parts PRIVATE /W4 /WX /EHsc /utf-8)
target_compile_definitions(mornye_parts PRIVATE
  NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_link_libraries(mornye_parts PRIVATE
  windowsapp.lib d3d12.lib dxgi.lib dxguid.lib)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  enable_testing()
  add_executable(parts_test parts_test.cpp)
  target_compile_features(parts_test PRIVATE cxx_std_20)
  target_link_libraries(parts_test PRIVATE mornye_parts)
  add_test(NAME parts_test COMMAND parts_test)
endif()
