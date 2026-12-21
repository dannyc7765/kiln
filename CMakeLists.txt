cmake_minimum_required(VERSION 3.20)
project(kiln CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(KILN_SCALAR "Build without SIMD kernels" OFF)
option(KILN_SANITIZE "Address and undefined-behaviour sanitizers" OFF)

find_package(Threads REQUIRED)
add_library(kilncore STATIC
  src/engine.cpp src/json.cpp src/kernels.cpp src/kv_cache.cpp src/model.cpp src/safetensors.cpp
  src/threadpool.cpp src/tokenizer.cpp src/unicode.cpp)
target_include_directories(kilncore PUBLIC src)
target_link_libraries(kilncore PUBLIC Threads::Threads)
target_compile_options(kilncore PUBLIC -Wall -Wextra)
if(NOT KILN_SCALAR AND CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
  # A fixed baseline rather than -march=native, so a build runs on any AVX2 machine.
  target_compile_options(kilncore PUBLIC -mavx2 -mfma -mf16c)
endif()
if(KILN_SANITIZE)
  target_compile_options(kilncore PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(kilncore PUBLIC -fsanitize=address,undefined)
endif()
if(WIN32)
  target_link_options(kilncore PUBLIC -static)
endif()

add_executable(kiln src/main.cpp)
target_link_libraries(kiln PRIVATE kilncore)

add_executable(bench_kv_memory bench/kv_memory.cpp)
target_link_libraries(bench_kv_memory PRIVATE kilncore)
add_executable(bench_scheduler bench/scheduler.cpp)
target_link_libraries(bench_scheduler PRIVATE kilncore)

enable_testing()
add_executable(unit_tests tests/unit_tests.cpp)
target_link_libraries(unit_tests PRIVATE kilncore)
add_test(NAME unit COMMAND unit_tests)
