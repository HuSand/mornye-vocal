# The vocal separation of the desktop app, as a library of its own that Dart
# loads. Configure this folder alone to run its tests.
cmake_minimum_required(VERSION 3.20)
project(mornye_vocals LANGUAGES CXX)

add_library(mornye_vocals_core STATIC
  dsp.cpp
  tuning.cpp
  stream.cpp
  ffmpeg_source.cpp
  windows_ml.cpp
  download.cpp
  model.cpp
  engine.cpp
)
target_compile_features(mornye_vocals_core PUBLIC cxx_std_20)
target_compile_options(mornye_vocals_core PUBLIC /W4 /WX /EHsc /utf-8
  # The signal processing is too slow for playback without optimization.
  $<$<CONFIG:Debug>:/O2 /Ob2>)
if(MSVC)
  # /RTC1 of the debug build does not go with /O2.
  string(REPLACE "/RTC1" "" CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG}")
endif()
target_compile_definitions(mornye_vocals_core PUBLIC
  NOMINMAX WIN32_LEAN_AND_MEAN UNICODE _UNICODE)
target_link_libraries(mornye_vocals_core PUBLIC
  windowsapp.lib d3d12.lib dxgi.lib dxguid.lib winhttp.lib bcrypt.lib ole32.lib)

add_library(mornye_vocals SHARED api.cpp)
target_link_libraries(mornye_vocals PRIVATE mornye_vocals_core)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  enable_testing()
  add_executable(vocals_test vocals_test.cpp)
  target_link_libraries(vocals_test PRIVATE mornye_vocals_core)
  add_test(NAME vocals_test COMMAND vocals_test)
endif()
