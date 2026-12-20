cmake_minimum_required(VERSION 3.16)
#
# Project details
#
project(
  "vm-bpf"
  VERSION 0.9.0
  LANGUAGES C CXX
)

if(NOT DEFINED BPFTIME_LLVM_JIT)
  set(BPFTIME_LLVM_JIT ON CACHE BOOL "Use LLVM as jit backend.")
endif()

if(NOT DEFINED BPFTIME_UBPF_JIT)
  set(BPFTIME_UBPF_JIT ON CACHE BOOL "Use uBPF as jit backend.")
endif()


if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug")
endif()

if(BPFTIME_LLVM_JIT AND NOT DEFINED SPDLOG_INCLUDE)
  message(STATUS "Adding spdlog seperately..")
  # spdlog: compile without C++ exceptions (exports SPDLOG_NO_EXCEPTIONS and FMT_EXCEPTIONS=0)
  set(SPDLOG_NO_EXCEPTIONS ON CACHE BOOL "Compile spdlog without C++ exceptions" FORCE)
  add_subdirectory(../third_party/spdlog ${CMAKE_CURRENT_BINARY_DIR}/spdlog)
  set(SPDLOG_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/../third_party/spdlog/include)
endif()

if(${BPFTIME_BUILD_STANDALONE_VM})
  include(../cmake/libbpf.cmake)
  add_subdirectory(../third_party/argparse ${CMAKE_CURRENT_BINARY_DIR}/argparse)
endif()

if(NOT BPFTIME_LLVM_JIT AND NOT BPFTIME_UBPF_JIT)
  message(FATAL_ERROR "Enable at least one of BPFTIME_LLVM_JIT or BPFTIME_UBPF_JIT.")
endif()

add_subdirectory(compat)
add_subdirectory(vm-core)

#
# Unit testing setup
#
if(BPFTIME_ENABLE_UNIT_TESTING)
  enable_testing()
  message(STATUS "Build unit tests for the project. Tests should always be found in the test folder\n")
  if(BPFTIME_UBPF_JIT AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    foreach(test IN ITEMS lifetime jit_buffer local_calls)
      set(target bpftime_ubpf_${test}_test)
      add_executable(${target} test/ubpf_${test}.cpp)
      target_link_libraries(${target} PRIVATE bpftime_vm)
      target_compile_features(${target} PRIVATE cxx_std_17)
      add_test(NAME bpftime_ubpf_${test} COMMAND ${target})
    endforeach()
    target_link_options(bpftime_ubpf_lifetime_test PRIVATE
      -Wl,--wrap=ubpf_create -Wl,--wrap=ubpf_destroy)
  endif()
endif()
