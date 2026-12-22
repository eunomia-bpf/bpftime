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

if(NOT BPFTIME_UBPF_JIT)
  message(FATAL_ERROR "The host VM requires uBPF.")
endif()

if(BPFTIME_LLVM_JIT)
  # The Rust binding links the vendored archive by its unsuffixed name.
  if(TARGET spdlog)
    set_property(TARGET spdlog PROPERTY DEBUG_POSTFIX "")
  endif()
  # Keep the compiler archive private to server and device consumers.
  function(add_llvmbpf)
    set(BUILD_SHARED_LIBS OFF)
    set(BPFTIME_LLVM_JIT OFF) # Skip the upstream standalone CLI.
    if(BPFTIME_ENABLE_UNIT_TESTING AND NOT TARGET Catch2)
      add_subdirectory(../third_party/Catch2 Catch2)
    endif()
    add_subdirectory(llvm-jit)
    if(TARGET llvm_jit_tests AND TARGET libbpf)
      add_dependencies(llvm_jit_tests libbpf)
    endif()
  endfunction()
  add_llvmbpf()
endif()

if(BPFTIME_ENABLE_UNIT_TESTING)
  enable_testing()
endif()

add_subdirectory(compat)
add_subdirectory(vm-core)
