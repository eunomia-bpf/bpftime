cmake_minimum_required(VERSION 3.15)

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# C standard
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)

#
# Project details
#
project(
  "runtime"
  VERSION 0.9.0
  LANGUAGES C CXX
)

#
# Set project options
#
include(${CMAKE_CURRENT_SOURCE_DIR}/../cmake/StandardSettings.cmake)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug")
endif()

message(STATUS "Started CMake for ${PROJECT_NAME} v${PROJECT_VERSION}...\n")

if(UNIX)
  add_compile_options("$<$<CONFIG:DEBUG>:-D_DEBUG>") # this will allow to use same _DEBUG macro available in both Linux as well as Windows - MSCV environment. Easy to put Debug specific code.
endif(UNIX)

#
# Prevent building in the source directory
#
if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
  message(FATAL_ERROR "In-source builds not allowed. Please make a new directory (called a build directory) and run CMake from there.\n")
endif()

#
# Create library, setup header and source files
#
find_package(Boost REQUIRED)

# Find all headers and implementation files
if(NOT DEFINED ARCH)
  set(ARCH ${CMAKE_SYSTEM_PROCESSOR})
endif()

message(STATUS "Building for architecture: ${ARCH}")

set(sources
  src/attach/bpf_attach_ctx.cpp

  src/handler/handler_manager.cpp
  src/handler/map_handler.cpp
  src/handler/perf_event_handler.cpp
  src/handler/prog_handler.cpp

  src/bpftime_shm.cpp
  src/bpftime_shm_internal.cpp
  src/bpftime_prog.cpp
  src/bpftime_config.cpp
  src/ufunc.cpp
  src/bpf_helper.cpp
  src/platform_utils.cpp

  src/bpf_map/userspace/array_map.cpp
  src/bpf_map/userspace/fix_hash_map.cpp
  src/bpf_map/userspace/ringbuf_map.cpp
  src/bpf_map/userspace/perf_event_array_map.cpp
  src/bpf_map/userspace/per_cpu_array_map.cpp
  src/bpf_map/userspace/per_cpu_hash_map.cpp
  src/bpf_map/userspace/prog_array.cpp
  src/bpf_map/userspace/stack_trace_map.cpp

)

if(BPFTIME_ENABLE_CUDA_ATTACH OR BPFTIME_ENABLE_ROCM_ATTACH)
  list(APPEND sources src/attach/bpf_attach_ctx_gpu.cpp)
endif()

if(${BPFTIME_ENABLE_CUDA_ATTACH})
  list(APPEND sources src/attach/bpf_attach_ctx_cuda.cpp)
  list(APPEND sources src/bpf_map/gpu/nv_gpu_gdrcopy.cpp)
  # Device (cuMemAlloc + CUDA IPC) and host (cudaHostRegister) GPU arrays
  list(APPEND sources src/bpf_map/gpu/nv_gpu_array_map.cpp)
  list(APPEND sources src/bpf_map/gpu/nv_gpu_ringbuf_map.cpp)
  list(APPEND sources src/bpf_map/gpu_kernel_shared/array_map_kernel_gpu.cpp)
  list(APPEND sources src/bpf_map/gpu/nv_gpu_shared_hash_map.cpp)
endif()

if(UNIX AND NOT APPLE AND BPFTIME_BUILD_WITH_LIBBPF)
  list(APPEND sources
    src/bpf_map/shared/kernel_user_map.cpp
    src/bpf_map/shared/perf_event_array_kernel_user.cpp
  )
endif()

set(headers
  include/
)
message(INFO " Headers: ${headers}")

# --- no_std Rust runtime crate (runtime/Cargo.toml) -------------------------
# Zero-dependency staticlib, built fully offline. Cross builds pass the
# matching Rust target triple; the post-build nm gate rejects any libc heap,
# unwinding, panic, or abort symbol leaking into the archive.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
find_program(PYTHON_EXECUTABLE NAMES python3 python REQUIRED)
set(RUNTIME_RS_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(RUNTIME_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
if(CMAKE_HOST_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$" AND
   CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  set(RUNTIME_RS_TRIPLE aarch64-unknown-linux-gnu)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64$")
  set(RUNTIME_RS_TRIPLE riscv64gc-unknown-linux-gnu)
endif()
if(DEFINED RUNTIME_RS_TRIPLE)
  set(RUNTIME_RS_CARGO_LIB ${RUNTIME_RS_TARGET_DIR}/${RUNTIME_RS_TRIPLE}/release/libbpftime_runtime_rs.a)
  set(RUNTIME_RS_CARGO_TARGET_ARGS --target ${RUNTIME_RS_TRIPLE})
else()
  set(RUNTIME_RS_CARGO_LIB ${RUNTIME_RS_TARGET_DIR}/release/libbpftime_runtime_rs.a)
  set(RUNTIME_RS_CARGO_TARGET_ARGS "")
endif()
# The pruned archive keeps only objects reachable from the crate itself, so
# unused compiler_builtins members (and their libc/abort undefined symbols)
# cannot reach the link line or the nm gate.
set(RUNTIME_RS_LIB ${CMAKE_CURRENT_BINARY_DIR}/libbpftime_runtime_rs.a)
file(GLOB RUNTIME_RS_SOURCES CONFIGURE_DEPENDS "${RUNTIME_RS_DIR}/src/*.rs")
add_custom_command(
  OUTPUT ${RUNTIME_RS_LIB}
  DEPENDS ${RUNTIME_RS_SOURCES} ${RUNTIME_RS_DIR}/Cargo.toml
  COMMAND ${CARGO_EXECUTABLE} build --release --offline
          --manifest-path ${RUNTIME_RS_DIR}/Cargo.toml
          --target-dir ${RUNTIME_RS_TARGET_DIR}
          ${RUNTIME_RS_CARGO_TARGET_ARGS}
  COMMAND ${PYTHON_EXECUTABLE} ${RUNTIME_RS_DIR}/prune_staticlib.py
          ${RUNTIME_RS_CARGO_LIB} ${RUNTIME_RS_LIB} bpftime_runtime_rs
  COMMAND ${PYTHON_EXECUTABLE} ${RUNTIME_RS_DIR}/check_symbols.py ${RUNTIME_RS_LIB}
  WORKING_DIRECTORY ${RUNTIME_RS_DIR}
  VERBATIM)
add_custom_target(bpftime_runtime_rs ALL DEPENDS ${RUNTIME_RS_LIB})

# Keep constructor-based self-registration; do not add centralized registry

add_library(
  ${PROJECT_NAME}
  ${sources}
)
set_property(TARGET ${PROJECT_NAME} PROPERTY CXX_STANDARD 20)
if(${BPFTIME_LLVM_JIT})
  target_compile_definitions(${PROJECT_NAME} PUBLIC BPFTIME_LLVM_JIT=1)
else()
  target_compile_definitions(${PROJECT_NAME} PUBLIC DEFAULT_VM_NAME="ubpf")
endif()
if(${BPFTIME_UBPF_JIT})
  target_compile_definitions(${PROJECT_NAME} PUBLIC BPFTIME_UBPF_JIT=1)
endif()
add_custom_command(
  OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/syscall_id_list.h
  COMMAND /bin/bash ${CMAKE_CURRENT_SOURCE_DIR}/generate_syscall_id_table.sh "${CMAKE_CURRENT_BINARY_DIR}/syscall_id_list.h"
  USES_TERMINAL
)
add_custom_target(
  syscall_id_table
  DEPENDS ${CMAKE_CURRENT_BINARY_DIR}/syscall_id_list.h
)

message(INFO " Found the following boost include dirs : ${Boost_INCLUDE_DIRS}")


target_include_directories(${PROJECT_NAME}
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../vm/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/include
  ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
  ${CMAKE_CURRENT_BINARY_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../third_party
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${SPDLOG_INCLUDE}
  ${Boost_INCLUDE_DIRS}
)

target_link_libraries(${PROJECT_NAME}
  PUBLIC
  bpftime_vm
  spdlog::spdlog
  bpftime_base_attach_impl
)

# PUBLIC because lpm_trie_map.hpp (included directly by the unit tests and
# other maps) emits calls into the Rust archive; the C ABI header already
# lives in runtime/include, which is on the public include path above.
target_link_libraries(${PROJECT_NAME} PUBLIC ${RUNTIME_RS_LIB})
# Explicit target dependency: linking the archive by path alone does not carry
# the custom command's build rule into a targeted GNU-Make build of a downstream
# consumer (e.g. the nginx attach example), which otherwise fails with
# "No rule to make target '.../libbpftime_runtime_rs.a'". This makes every link
# of `runtime` depend on the archive in both Make and Ninja, full and targeted.
add_dependencies(${PROJECT_NAME} bpftime_runtime_rs)

# Attach backends (trap/frida) sit behind base_attach_impl virtuals, so the
# core links no concrete backend and sets no backend-availability macro.

if(UNIX AND NOT APPLE)
  target_link_libraries(${PROJECT_NAME} PUBLIC ${CMAKE_DL_LIBS})
  # glibc before 2.34 keeps shm_open/shm_unlink (used by the shared-memory
  # runtime) in librt; newer glibc and Darwin libSystem export them from libc.
  target_link_libraries(${PROJECT_NAME} PUBLIC rt)
endif()


if(${BPFTIME_ENABLE_CUDA_ATTACH})
  include(../cmake/cuda.cmake)
  find_cuda()
  message(STATUS "runtime CUDA libs= ${CUDA_LIBS}")
  target_include_directories(${PROJECT_NAME} PUBLIC ${CUDA_INCLUDE_PATH} ${NV_ATTACH_IMPL_INCLUDE})
  target_link_directories(${PROJECT_NAME} PUBLIC ${CUDA_LIBRARY_PATH})
  target_link_libraries(${PROJECT_NAME} PUBLIC ${CUDA_LIBS} bpftime_nv_attach_impl cuda)
  target_compile_definitions(${PROJECT_NAME} PUBLIC BPFTIME_ENABLE_CUDA_ATTACH=1)
  add_dependencies(${PROJECT_NAME} bpftime_vm_compat llvmbpf_vm bpftime_nv_attach_impl)
  target_link_libraries(${PROJECT_NAME} PUBLIC bpftime_vm_compat llvmbpf_vm bpftime_nv_attach_impl)
  target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../vm/llvm-jit/include)
endif()
if(${BPFTIME_ENABLE_ROCM_ATTACH})
  include(../cmake/rocm.cmake)
  find_rocm()
  message(STATUS "runtime rocm libs= ${ROCM_LIBS}")
  target_include_directories(${PROJECT_NAME} PUBLIC ${ROCM_INCLUDE_PATH} ${ROCM_ATTACH_IMPL_INCLUDE})
  target_link_directories(${PROJECT_NAME} PUBLIC ${ROCM_LIBRARY_PATH})
  target_link_libraries(${PROJECT_NAME} PUBLIC ${ROCM_LIBS} bpftime_rocm_attach_impl)
  target_compile_definitions(${PROJECT_NAME} PUBLIC BPFTIME_ENABLE_ROCM_ATTACH=1)
  add_dependencies(${PROJECT_NAME} bpftime_vm_compat llvmbpf_vm bpftime_rocm_attach_impl)
  target_link_libraries(${PROJECT_NAME} PUBLIC bpftime_vm_compat llvmbpf_vm bpftime_rocm_attach_impl)
  target_include_directories(${PROJECT_NAME} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../vm/llvm-jit/include)
endif()

set(RUNTIME_DEPS bpftime_vm spdlog::spdlog bpftime_base_attach_impl)
if(${BPFTIME_BUILD_WITH_LIBBPF})
  # copy_headers materialises the libbpf uapi headers into ${LIBBPF_INCLUDE_DIRS},
  # which the sources below include as "linux/perf_event.h". Depending only on
  # `libbpf` (the download step) leaves the copies racing the compile, so a
  # partially written header surfaces as "unterminated #ifndef".
  list(APPEND RUNTIME_DEPS libbpf copy_headers)
endif()
add_dependencies(${PROJECT_NAME} ${RUNTIME_DEPS})

if(${ENABLE_EBPF_VERIFIER})
  target_include_directories(${PROJECT_NAME} PRIVATE ${BPFTIME_VERIFIER_INCLUDE})
  target_link_libraries(${PROJECT_NAME} PRIVATE bpftime-verifier)
  add_dependencies(${PROJECT_NAME} bpftime-verifier)
  target_compile_definitions(${PROJECT_NAME} PRIVATE ENABLE_EBPF_VERIFIER ENABLE_BPFTIME_VERIFIER)
endif()

message(DEBUG "Found the following sources: ${sources}")

message(DEBUG "Found the following headers: ${headers}")

# set the -static flag for static linking
if(NOT BPFTIME_ENABLE_ASAN)
  # set the -static flag for static linking
  # set_target_properties(${test_name}_Tests PROPERTIES LINK_FLAGS "-static")
  # need on qemu-user
endif()

message(STATUS "Added all header and implementation files.\n")

#
# Set the project standard and warnings
#
set_project_warnings(runtime)

message(DEBUG "Applied compiler warnings. Using standard ${CMAKE_CXX_STANDARD}.")

if(APPLE)
  find_library(COCOA_LIBRARY Cocoa)
  find_library(FOUNDATION_LIBRARY Foundation)
  find_library(APPKIT_LIBRARY AppKit)
  find_library(COREF_LIBRARY CoreFoundation)
  find_library(RESOLV_LIBRARY resolv)
  mark_as_advanced(COCOA_LIBRARY FOUNDATION_LIBRARY APPKIT_LIBRARY COREF_LIBRARY RESOLV_LIBRARY)
  set(EXTRA_LIBS ${COCOA_LIBRARY} ${FOUNDATION_LIBRARY} ${APPKIT_LIBRARY} ${COREF_LIBRARY} ${RESOLV_LIBRARY})
  # Linux uapi constants (enum bpf_map_type, map/stack flags) have no native
  # Darwin header. Provide them via the cross-platform compat shim; placed first
  # so "linux/bpf.h" resolves here instead of failing on Apple. Linux builds do
  # not add this path and keep using the genuine kernel header.
  target_include_directories(${PROJECT_NAME} BEFORE PUBLIC
			     ${CMAKE_CURRENT_SOURCE_DIR}/compat/darwin/include)
endif()

set(RUNTIME_LINK_LIBS
  -lpthread -lm -ldl
  bpftime_base_attach_impl
  ${EXTRA_LIBS}
)
set(RUNTIME_INCLUDE_DIRS
  $<INSTALL_INTERFACE:runtime>
  $<INSTALL_INTERFACE:runtime/src>
  $<INSTALL_INTERFACE:include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
)
if(${BPFTIME_BUILD_WITH_LIBBPF})
  list(APPEND RUNTIME_LINK_LIBS ${LIBBPF_LIBRARIES} -lelf -lz)
  list(APPEND RUNTIME_INCLUDE_DIRS ${LIBBPF_INCLUDE_DIRS}/uapi ${LIBBPF_INCLUDE_DIRS})
else()
  list(APPEND RUNTIME_LINK_LIBS -lz)
endif()
target_link_libraries(${PROJECT_NAME} PUBLIC ${RUNTIME_LINK_LIBS})
target_include_directories(${PROJECT_NAME} PUBLIC ${RUNTIME_INCLUDE_DIRS})

# Lookup and helper paths run while libc may hold the allocator lock, so a
# general-dynamic TLS access that reaches __tls_get_addr can re-enter malloc and
# hang. The agent already places its PT_TLS segment in static TLS (its
# attach-time variables are initial-exec), so compiling the runtime the same
# way only removes __tls_get_addr calls and adds no static TLS.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MSVC)
  target_compile_options(${PROJECT_NAME} PRIVATE -ftls-model=initial-exec)
endif()

message(DEBUG "Successfully added all dependencies and linked against them.")

set(BPFTIME_RUNTIME_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_subdirectory(agent)

if(BPFTIME_ENABLE_FUZZING)
  add_subdirectory(fuzz)
endif()

#
# Unit testing setup
#
if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF)
  enable_testing()
  message(STATUS "Build unit tests for the runtime. Tests should always be found in the unit-test folder\n")
  add_subdirectory(unit-test)
endif()

if(${TEST_LCOV})
  target_compile_options(${PROJECT_NAME} PUBLIC -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
  target_link_options(${PROJECT_NAME} PUBLIC -fprofile-arcs)
endif()
