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

if(NOT DEFINED SPDLOG_INCLUDE)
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
  message(WARNING "No built-in VMs has been enabled.")
endif()

add_subdirectory(compat)
add_subdirectory(vm-core)

if(NOT MSVC)
  foreach(_target IN ITEMS bpftime_vm bpftime_ubpf_vm_obj bpftime_llvm_vm_obj)
    if(TARGET ${_target})
      target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
    endif()
  endforeach()
endif()

#
# Unit testing setup
#
if(BPFTIME_ENABLE_UNIT_TESTING)
  enable_testing()
  message(STATUS "Build unit tests for the project. Tests should always be found in the test folder\n")
  if(BPFTIME_UBPF_JIT AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Retain the uBPF factory registration from the static library.
    add_executable(bpftime_ubpf_lifetime_test
      test/ubpf_lifetime.cpp
      $<TARGET_OBJECTS:bpftime_ubpf_vm_obj>)
    target_link_libraries(bpftime_ubpf_lifetime_test PRIVATE bpftime_vm bpftime_ubpf_vm)
    target_include_directories(bpftime_ubpf_lifetime_test PRIVATE
      compat/ubpf-vm)
    target_compile_features(bpftime_ubpf_lifetime_test PRIVATE cxx_std_17)
    target_link_options(bpftime_ubpf_lifetime_test PRIVATE
      -Wl,--wrap=ubpf_create -Wl,--wrap=ubpf_destroy)
    add_test(NAME bpftime_ubpf_lifetime COMMAND bpftime_ubpf_lifetime_test)

    add_executable(bpftime_ubpf_jit_buffer_test
      test/ubpf_jit_buffer.cpp
      $<TARGET_OBJECTS:bpftime_ubpf_vm_obj>)
    target_link_libraries(bpftime_ubpf_jit_buffer_test PRIVATE bpftime_vm bpftime_ubpf_vm)
    target_include_directories(bpftime_ubpf_jit_buffer_test PRIVATE
      compat/ubpf-vm)
    target_compile_features(bpftime_ubpf_jit_buffer_test PRIVATE cxx_std_17)
    add_test(NAME bpftime_ubpf_jit_buffer COMMAND bpftime_ubpf_jit_buffer_test)

    add_executable(bpftime_ubpf_local_calls_test
      test/ubpf_local_calls.cpp
      $<TARGET_OBJECTS:bpftime_ubpf_vm_obj>)
    target_link_libraries(bpftime_ubpf_local_calls_test PRIVATE bpftime_vm bpftime_ubpf_vm)
    target_include_directories(bpftime_ubpf_local_calls_test PRIVATE
      compat/ubpf-vm)
    target_compile_features(bpftime_ubpf_local_calls_test PRIVATE cxx_std_17)
    add_test(NAME bpftime_ubpf_local_calls COMMAND bpftime_ubpf_local_calls_test)
  endif()
endif()
