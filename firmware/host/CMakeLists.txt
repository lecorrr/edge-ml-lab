# The firmware's portable code (firmware/common) and TFLite Micro, built for this computer.
#
# The replay check here runs the same detector, the same TFLite Micro reference kernels and the
# same golden data as the board. It needs no ESP-IDF and no hardware, so it runs on every push.
#
#   cmake -S firmware/host -B build/host -G Ninja -DTFLM_DIR=build/deps/esp-tflite-micro
#   cmake --build build/host && ctest --test-dir build/host --output-on-failure
cmake_minimum_required(VERSION 3.16)
project(edgeml_firmware_host CXX)

set(TFLM_DIR "" CACHE PATH "esp-tflite-micro checkout; firmware/host/fetch_tflm.sh makes one")
set(MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../esp32s3/main/model"
    CACHE PATH "files written by `edgeml sensors export`")
if(NOT EXISTS "${TFLM_DIR}/tensorflow/lite/micro/micro_interpreter.h")
  message(FATAL_ERROR "TFLM_DIR='${TFLM_DIR}' is not an esp-tflite-micro checkout")
endif()
if(NOT EXISTS "${MODEL_DIR}/model_config.h")
  message(FATAL_ERROR "no model files in '${MODEL_DIR}': run `edgeml sensors export` first")
endif()

set(EDGEML_SANITIZE "" CACHE STRING "sanitizers for every target, e.g. address,undefined")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
# As on the board: no exceptions, no RTTI.
add_compile_options(-fno-exceptions -fno-rtti)
if(EDGEML_SANITIZE)
  # This build exists only to check the code, so any sanitizer report ends the run.
  add_compile_options(-fsanitize=${EDGEML_SANITIZE} -fno-sanitize-recover=all -fno-omit-frame-pointer)
  add_link_options(-fsanitize=${EDGEML_SANITIZE})
endif()

# TFLite Micro with its reference kernels: the sources esp-tflite-micro's own CMakeLists.txt
# lists, minus the ESP-specific timer and the esp-nn kernels.
set(micro "${TFLM_DIR}/tensorflow/lite/micro")
file(GLOB reference_kernels "${micro}/kernels/*.cc")
add_library(tflm STATIC
  ${micro}/debug_log.cc
  ${micro}/flatbuffer_conversions.cc
  ${micro}/flatbuffer_utils.cc
  ${micro}/memory_helpers.cc
  ${micro}/micro_allocation_info.cc
  ${micro}/micro_allocator.cc
  ${micro}/micro_common.cc
  ${micro}/micro_context.cc
  ${micro}/micro_interpreter_context.cc
  ${micro}/micro_interpreter_graph.cc
  ${micro}/micro_interpreter.cc
  ${micro}/micro_log.cc
  ${micro}/micro_op_resolver.cc
  ${micro}/micro_profiler.cc
  ${micro}/micro_resource_variable.cc
  ${micro}/micro_time.cc
  ${micro}/micro_utils.cc
  ${micro}/recording_micro_allocator.cc
  ${micro}/system_setup.cc
  ${micro}/memory_planner/greedy_memory_planner.cc
  ${micro}/memory_planner/linear_memory_planner.cc
  ${micro}/arena_allocator/non_persistent_arena_buffer_allocator.cc
  ${micro}/arena_allocator/persistent_arena_buffer_allocator.cc
  ${micro}/arena_allocator/recording_single_arena_buffer_allocator.cc
  ${micro}/arena_allocator/single_arena_buffer_allocator.cc
  ${micro}/kernels/internal/common.cc
  ${micro}/kernels/internal/portable_tensor_utils.cc
  ${micro}/kernels/internal/quantization_util.cc
  ${micro}/kernels/internal/tensor_ctypes.cc
  ${reference_kernels})
target_include_directories(tflm SYSTEM PUBLIC
  "${TFLM_DIR}" "${TFLM_DIR}/third_party/flatbuffers/include" "${TFLM_DIR}/third_party/kissfft")
target_compile_definitions(tflm PUBLIC
  TF_LITE_STATIC_MEMORY TF_LITE_DISABLE_X86_NEON
  FLATBUFFERS_LOCALE_INDEPENDENT=0 FLATBUFFERS_PREFER_PRINTF=1)
target_compile_options(tflm PRIVATE -O2 -w)  # third-party code: its warnings are not ours to fix

# Our code: the files the ESP-IDF build compiles, with warnings as errors.
set(common "${CMAKE_CURRENT_SOURCE_DIR}/../common")
add_library(edgeml_firmware STATIC
  ${common}/detector.cc ${common}/replay.cc ${common}/app.cc ${MODEL_DIR}/model_data.cc)
target_include_directories(edgeml_firmware PUBLIC "${common}" "${MODEL_DIR}")
target_link_libraries(edgeml_firmware PUBLIC tflm)
# -O2 as on the board: some warnings (maybe-uninitialized) only exist with optimisation.
set(strict -O2 -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -ffp-contract=off)
target_compile_options(edgeml_firmware PRIVATE ${strict})

add_executable(replay_host host_main.cc)
target_link_libraries(replay_host PRIVATE edgeml_firmware)
target_compile_options(replay_host PRIVATE ${strict})

add_executable(unit_tests test_units.cc)
target_link_libraries(unit_tests PRIVATE edgeml_firmware)
target_compile_options(unit_tests PRIVATE ${strict})

enable_testing()
add_test(NAME units COMMAND unit_tests)
add_test(NAME replay COMMAND replay_host)
