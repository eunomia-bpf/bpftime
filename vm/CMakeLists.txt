cmake_minimum_required(VERSION 3.16)
#
# Project details
#
project(
  "vm-bpf"
  VERSION 0.9.0
  LANGUAGES C CXX
)

option(BPFTIME_LLVM_JIT "Build the server-side AOT compiler" OFF)

if(NOT DEFINED BPFTIME_UBPF_JIT)
  set(BPFTIME_UBPF_JIT ON CACHE BOOL "Use uBPF as jit backend.")
endif()


if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug")
endif()

if(${BPFTIME_BUILD_STANDALONE_VM})
  include(../cmake/libbpf.cmake)
endif()

if(NOT BPFTIME_UBPF_JIT)
  message(FATAL_ERROR "The host VM requires uBPF.")
endif()

if(BPFTIME_ENABLE_UNIT_TESTING)
  enable_testing()
endif()

add_subdirectory(compat)
add_subdirectory(vm-core)
