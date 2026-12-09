# firmware/common with TensorFlow Lite Micro and CMSIS-NN for one Cortex-M core: an image QEMU
# runs (the replay check over semihosting) and, per part, an image linked against that part's
# memory, so a part it does not fit fails the build.
#   cmake -S firmware/cortexm -B build/cortexm-m4 -G Ninja \
#     -DCMAKE_TOOLCHAIN_FILE=firmware/cortexm/toolchain.cmake -DEDGEML_CPU=cortex-m4 \
#     -DDEPS_DIR=build/deps/cortexm -DMODEL_DIR=firmware/esp32s3/main/model
cmake_minimum_required(VERSION 3.25)
project(edgeml_firmware_cortexm C CXX ASM)

set(DEPS_DIR "" CACHE PATH "tflite-micro, CMSIS-NN and flatbuffers; fetch_deps.sh makes them")
set(MODEL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../esp32s3/main/model"
    CACHE PATH "files written by `edgeml sensors export`")
foreach(dep tflite-micro CMSIS-NN flatbuffers)
  if(NOT IS_DIRECTORY "${DEPS_DIR}/${dep}")
    message(FATAL_ERROR "DEPS_DIR='${DEPS_DIR}' has no ${dep}: run firmware/cortexm/fetch_deps.sh")
  endif()
endforeach()
if(NOT EXISTS "${MODEL_DIR}/model_config.h")
  message(FATAL_ERROR "no model files in '${MODEL_DIR}': run `edgeml sensors export` first")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(EDGEML_KERNELS "cmsis_nn" CACHE STRING "cmsis_nn, or reference for TFLM's portable kernels")
if(EDGEML_KERNELS STREQUAL "cmsis_nn")
  # CMSIS-NN's int8 kernels, at -O3 rather than its default -Ofast: no fast-math anywhere.
  set(CMSIS_OPTIMIZATION_LEVEL "-O3" CACHE STRING "" FORCE)
  add_subdirectory("${DEPS_DIR}/CMSIS-NN" cmsis-nn EXCLUDE_FROM_ALL SYSTEM)
  # TFLM then takes every kernel CMSIS-NN has in place of the reference one.
  set(TFLM_OPTIMIZED_KERNELS "cmsis_nn" CACHE STRING "" FORCE)
elseif(EDGEML_KERNELS STREQUAL "reference")
  set(TFLM_OPTIMIZED_KERNELS "" CACHE STRING "" FORCE)
else()
  message(FATAL_ERROR "EDGEML_KERNELS='${EDGEML_KERNELS}': expected cmsis_nn or reference")
endif()
set(TFLM_FLATBUFFERS_DIR "${DEPS_DIR}/flatbuffers" CACHE PATH "" FORCE)
set(TFLM_ENABLE_SIGNAL OFF CACHE BOOL "" FORCE)
set(TFLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(TFLM_INSTALL OFF CACHE BOOL "" FORCE)
# SYSTEM: their headers' warnings are theirs; ours are errors.
add_subdirectory("${DEPS_DIR}/tflite-micro" tflm EXCLUDE_FROM_ALL SYSTEM)

set(common "${CMAKE_CURRENT_SOURCE_DIR}/../common")
add_library(edgeml_firmware STATIC
  ${common}/detector.cc ${common}/replay.cc ${common}/app.cc ${MODEL_DIR}/model_data.cc)
target_include_directories(edgeml_firmware PUBLIC "${common}" "${MODEL_DIR}")
target_link_libraries(edgeml_firmware PUBLIC tflm::micro)
# As on the host: -ffp-contract=off keeps the FPU from fusing a multiply-add that Python rounds twice.
set(strict -O2 -Wall -Wextra -Werror -Wshadow -Wdouble-promotion -ffp-contract=off
    -fno-exceptions -fno-rtti)
target_compile_options(edgeml_firmware PRIVATE ${strict})

# One image: `name`, the platform string it prints, its memory, and how it talks: "qemu" through
# semihosting, "board" through ITM with the system calls in board_syscalls.c.
function(edgeml_image name platform flash_origin flash_size ram_origin ram_size console)
  set(script "${CMAKE_CURRENT_BINARY_DIR}/${name}.ld")
  file(WRITE "${script}"
    "MEMORY\n{\n"
    "  FLASH (rx) : ORIGIN = ${flash_origin}, LENGTH = ${flash_size}\n"
    "  RAM (rwx) : ORIGIN = ${ram_origin}, LENGTH = ${ram_size}\n}\n"
    "INCLUDE \"${CMAKE_CURRENT_SOURCE_DIR}/ld/sections.ld\"\n")
  if(console STREQUAL "qemu")
    add_executable(${name} cortexm_main.cc startup.c qemu_console.c)
  else()
    add_executable(${name} cortexm_main.cc startup.c board_syscalls.c)
  endif()
  set_target_properties(${name} PROPERTIES SUFFIX ".elf")
  target_link_libraries(${name} PRIVATE edgeml_firmware)
  target_compile_definitions(${name} PRIVATE "EDGEML_PLATFORM=\"${platform}\"")
  target_compile_options(${name} PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:${strict}> $<$<COMPILE_LANGUAGE:C>:-O2 -Wall -Wextra -Werror>)
  if(console STREQUAL "qemu")
    target_compile_definitions(${name} PRIVATE EDGEML_QEMU)
    set(specs --specs=rdimon.specs)
  else()
    set(specs --specs=nano.specs -u _printf_float)
  endif()
  target_link_options(${name} PRIVATE ${specs} -T "${script}"
    "-Wl,-Map=${CMAKE_CURRENT_BINARY_DIR}/${name}.map" -Wl,--print-memory-usage)
  set_property(TARGET ${name} APPEND PROPERTY LINK_DEPENDS
    "${script}" "${CMAKE_CURRENT_SOURCE_DIR}/ld/sections.ld")
endfunction()

# The parts: flash and RAM as each datasheet gives them, from the start of each region.
if(EDGEML_CPU STREQUAL "cortex-m4")
  edgeml_image(qemu-mps2-an386 "qemu mps2-an386, Cortex-M4 (-icount: 1 us = 1000 instructions)"
    0x00000000 4M 0x20000000 4M qemu)
  edgeml_image(stm32l432kc "STM32L432KC (not run here)" 0x08000000 256K 0x20000000 64K board)
  edgeml_image(stm32f411ce "STM32F411CE (not run here)" 0x08000000 512K 0x20000000 128K board)
  edgeml_image(nrf52840 "nRF52840 (not run here)" 0x00000000 1024K 0x20000000 256K board)
else()
  # AN505 boots in the secure state from 0x10000000, the secure alias of its 4 MB code SSRAM;
  # 0x38000000 is the secure alias of its 4 MB of data SSRAM.
  edgeml_image(qemu-mps2-an505 "qemu mps2-an505, Cortex-M33 (-icount: 1 us = 1000 instructions)"
    0x10000000 4M 0x38000000 4M qemu)
  edgeml_image(nrf54l15 "nRF54L15 (not run here)" 0x00000000 1524K 0x20000000 256K board)
  edgeml_image(stm32u585 "STM32U585 (not run here)" 0x08000000 2048K 0x20000000 768K board)
endif()
