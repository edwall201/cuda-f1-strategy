cmake_minimum_required(VERSION 3.24)
project(cuda_f1_strategy VERSION 0.1.0 LANGUAGES CXX)

option(F1_ENABLE_CUDA "Build the CUDA engines" ON)
option(F1_PORTABLE "Build programs for another computer (scripts/package.ps1), without the paths of this one" OFF)
option(F1_ALL_RACES "Put races/laps into the page without a server: for a computer of your own" OFF)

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

# Apple's compiler comes without OpenMP. This is where Homebrew puts it, on a Mac with an Apple chip and with an Intel one.
if(APPLE AND NOT DEFINED OpenMP_ROOT)
  set(OpenMP_ROOT /opt/homebrew/opt/libomp /usr/local/opt/libomp)
endif()
if(EMSCRIPTEN)  # for a browser: without OpenMP, and without CUDA
  set(F1_ENABLE_CUDA OFF)
  add_compile_options(-fwasm-exceptions)
  add_link_options(-fwasm-exceptions -sALLOW_MEMORY_GROWTH -sSTACK_SIZE=1MB)
else()
  find_package(OpenMP REQUIRED COMPONENTS CXX)
endif()

add_library(f1_core STATIC
  src/data.cpp
  src/race.cpp
  src/planner.cpp
  src/race_file.cpp
  src/choice.cpp
  src/duel.cpp
  src/answers.cpp
  src/engines.cpp
  src/cpu/cpu_ref.cpp)
target_include_directories(f1_core PUBLIC include)
# Where the programs look for races/ and web/ if these are not next to them.
if(F1_PORTABLE)
  target_compile_definitions(f1_core PRIVATE F1_SOURCE_DIR=".")
else()
  target_compile_definitions(f1_core PRIVATE F1_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
endif()
target_link_libraries(f1_core PUBLIC $<TARGET_NAME_IF_EXISTS:OpenMP::OpenMP_CXX> PRIVATE f1_warnings)

# The vectorized CPU engines. Each instruction set has a file of its own, which only runs on a CPU that has it.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(AMD64|x86_64)$")
  target_sources(f1_core PRIVATE src/cpu/cpu_simd.cpp src/cpu/cpu_avx2.cpp src/cpu/cpu_avx512.cpp)
  target_compile_definitions(f1_core PUBLIC F1_HAS_AVX)
  if(MSVC)
    set(F1_AVX2_FLAGS /arch:AVX2)
    set(F1_AVX512_FLAGS /arch:AVX512)
  else()
    set(F1_AVX2_FLAGS -mavx2)
    set(F1_AVX512_FLAGS -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl)
  endif()
  set_source_files_properties(src/cpu/cpu_avx2.cpp PROPERTIES COMPILE_OPTIONS "${F1_AVX2_FLAGS}")
  set_source_files_properties(src/cpu/cpu_avx512.cpp PROPERTIES COMPILE_OPTIONS "${F1_AVX512_FLAGS}")
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  target_sources(f1_core PRIVATE src/cpu/cpu_simd.cpp src/cpu/cpu_neon.cpp)
  target_compile_definitions(f1_core PUBLIC F1_HAS_NEON)
elseif(EMSCRIPTEN)
  target_sources(f1_core PRIVATE src/cpu/cpu_simd.cpp src/cpu/cpu_wasm.cpp src/browser/workers.cpp src/browser/gpu_web.cpp)
  target_compile_definitions(f1_core PUBLIC F1_HAS_WASM)
  set_source_files_properties(src/cpu/cpu_wasm.cpp PROPERTIES COMPILE_OPTIONS "-msimd128")
endif()

if(F1_ENABLE_CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 86)  # RTX 30 series
  endif()
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  set(CMAKE_CUDA_STANDARD 17)
  set(CMAKE_CUDA_STANDARD_REQUIRED ON)

  add_library(f1_gpu STATIC
    src/gpu/gpu_info.cu
    src/gpu/gpu_v0.cu
    src/gpu/gpu_v1.cu
    src/gpu/gpu_v2.cu
    src/gpu/gpu_v4.cu
    src/gpu/gpu_v5.cu
    src/gpu/gpu_v6.cu
    src/gpu/gpu_warp.cu)
  target_include_directories(f1_gpu PUBLIC include PRIVATE src/gpu)
  target_compile_definitions(f1_gpu PUBLIC F1_HAS_CUDA)
  target_link_libraries(f1_gpu PUBLIC CUDA::cudart_static)
  if(NOT F1_PORTABLE)
    # Lets Nsight Compute show metrics by source line.
    target_compile_options(f1_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
  endif()
  target_link_libraries(f1_core PUBLIC f1_gpu)

  # What the GPU can do at most, for the roofline.
  add_executable(f1_ceilings apps/f1_ceilings.cu)
  target_include_directories(f1_ceilings PRIVATE include src/gpu)
  target_link_libraries(f1_ceilings PRIVATE CUDA::cudart_static)
endif()

# The page without a server, in build/site: the simulator runs in the browser.
if(EMSCRIPTEN)
  # -Wno-emcc: it warns that code would not compile if it catches exceptions and waits at the same place. There is none.
  set(F1_IN_WORKER -sENVIRONMENT=worker -sMODULARIZE -sEXPORT_NAME=createSimulator -sDYNAMIC_EXECUTION=0 -sFORCE_FILESYSTEM
    -sASYNCIFY -sASYNCIFY_STACK_SIZE=65536 -Wno-emcc)
  add_executable(f1_web apps/f1_web.cpp)
  target_link_libraries(f1_web PRIVATE f1_core f1_warnings)
  target_link_options(f1_web PRIVATE ${F1_IN_WORKER} -sEXPORTED_FUNCTIONS=_malloc,_free
    -sEXPORTED_RUNTIME_METHODS=ccall,FS,HEAPU8,UTF8ToString)
  add_custom_target(site ALL
    ${CMAKE_COMMAND} -DPROGRAMS=${CMAKE_CURRENT_BINARY_DIR} -DOUT=${CMAKE_CURRENT_BINARY_DIR}/site
      -DALL_RACES=${F1_ALL_RACES} -P ${CMAKE_CURRENT_SOURCE_DIR}/scripts/site.cmake
    DEPENDS f1_web)
  # gpu_web only runs in a browser. So the tests of the engines are there as well: tests/browser/test_gpu.mjs starts them.
  foreach(test exact random)
    add_executable(here_${test} tests/test_${test}.cpp)
    target_link_libraries(here_${test} PRIVATE f1_core f1_warnings)
    target_link_options(here_${test} PRIVATE ${F1_IN_WORKER} -sEXIT_RUNTIME -sEXPORTED_FUNCTIONS=_main,_malloc
      --embed-file ${CMAKE_CURRENT_SOURCE_DIR}/races/2024_spain.txt@${CMAKE_CURRENT_SOURCE_DIR}/races/2024_spain.txt)
  endforeach()
  # The other programs and tests run in Node, with the files of this computer.
  add_link_options(-sNODERAWFS)
endif()

foreach(app f1_strategy f1_forecast f1_bench)
  add_executable(${app} apps/${app}.cpp)
  target_link_libraries(${app} PRIVATE f1_core f1_warnings)
endforeach()

# The live page. cpp-httplib is one header (MIT license).
add_library(f1_live STATIC src/live_page.cpp)
target_include_directories(f1_live SYSTEM PRIVATE third_party/httplib)
find_package(Threads REQUIRED)
target_link_libraries(f1_live PUBLIC f1_core PRIVATE Threads::Threads f1_warnings)
add_executable(f1_server apps/f1_server.cpp)
target_link_libraries(f1_server PRIVATE f1_live f1_warnings)

enable_testing()

foreach(test rules race_file choice duel)
  add_executable(test_${test} tests/test_${test}.cpp)
  target_link_libraries(test_${test} PRIVATE f1_core f1_warnings)
  add_test(NAME ${test} COMMAND test_${test} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
endforeach()

add_executable(test_live_page tests/test_live_page.cpp)
target_include_directories(test_live_page SYSTEM PRIVATE third_party/httplib)
target_link_libraries(test_live_page PRIVATE f1_live Threads::Threads f1_warnings)
add_test(NAME live_page COMMAND test_live_page WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

# Every other engine against cpu_ref, race by race: in chosen scenarios, and in random ones.
foreach(test exact random)
  add_executable(test_${test} tests/test_${test}.cpp)
  target_link_libraries(test_${test} PRIVATE f1_core f1_warnings)
  add_test(NAME ${test} COMMAND test_${test} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  set_tests_properties(${test} PROPERTIES SKIP_RETURN_CODE 77)
endforeach()

# The page is tested in a browser, if there is Node with the package that drives one.
find_program(F1_NODE node DOC "Node, for the test of the page in a browser")
if(F1_NODE AND EXISTS "${CMAKE_SOURCE_DIR}/tests/browser/node_modules")
  add_test(NAME page COMMAND "${F1_NODE}" "${CMAKE_SOURCE_DIR}/tests/browser/test_page.mjs" $<TARGET_FILE_DIR:f1_server>
           WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
  # Next to the tests that use every core, the server gets too little of a small computer to answer in time.
  set_tests_properties(page PROPERTIES RUN_SERIAL TRUE)
else()
  message(STATUS "Without the test of the page in a browser: it needs npm ci --prefix tests/browser")
endif()

# The calibration is tested with races that the simulator makes up, if there is a Python with the packages it needs.
find_program(F1_PYTHON NAMES python3 python NAMES_PER_DIR
             HINTS "${CMAKE_SOURCE_DIR}/.venv/Scripts" "${CMAKE_SOURCE_DIR}/.venv/bin"
             DOC "Python with the packages of calibrate/requirements.txt")
set(F1_PYTHON_LACKS_PACKAGES TRUE)
if(F1_PYTHON)
  execute_process(COMMAND "${F1_PYTHON}" -c "import numpy, scipy" RESULT_VARIABLE F1_PYTHON_LACKS_PACKAGES
                  OUTPUT_QUIET ERROR_QUIET)
endif()
if(F1_PYTHON_LACKS_PACKAGES)
  message(STATUS "Without the test of the calibration: no Python with numpy and scipy")
else()
  add_test(NAME calibration
           COMMAND "${F1_PYTHON}" "${CMAKE_SOURCE_DIR}/tests/test_fit.py" $<TARGET_FILE:f1_forecast>)
endif()
