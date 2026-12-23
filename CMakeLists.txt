cmake_minimum_required(VERSION 3.24)
project(cuda_f1_strategy VERSION 0.1.0 LANGUAGES CXX)

option(F1_ENABLE_CUDA "Build the CUDA engines" ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# The CUDA headers contain UTF-8 characters. Without /utf-8, MSVC on a non-English code page (e.g. 950) emits C4819 for
# every translation unit that includes them.
if(MSVC)
  add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8> $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
endif()

add_library(f1_warnings INTERFACE)
target_compile_options(f1_warnings INTERFACE
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W4>
  $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<NOT:$<CXX_COMPILER_ID:MSVC>>>:-Wall -Wextra>)

find_package(OpenMP REQUIRED COMPONENTS CXX)

add_library(f1_core STATIC
  src/race.cpp
  src/planner.cpp
  src/engines.cpp
  src/cpu/cpu_ref.cpp)
target_include_directories(f1_core PUBLIC include)
target_link_libraries(f1_core PUBLIC OpenMP::OpenMP_CXX PRIVATE f1_warnings)

enable_testing()

add_executable(test_rules tests/test_rules.cpp)
target_link_libraries(test_rules PRIVATE f1_core f1_warnings)
add_test(NAME rules COMMAND test_rules)
