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
  src/kernel_support.cpp

  src/bpf_map/userspace/ringbuf_map.cpp
)

# GPU maps live in attach/nv_attach_impl and kernel-user shared maps in
# attach/kernel_user_map_impl; the core runtime compiles neither family.

set(headers
  include/
)
message(INFO " Headers: ${headers}")
message(INFO " Found the following sources: ${sources}")

# Keep constructor-based self-registration; do not add centralized registry

add_library(
  ${PROJECT_NAME}
  ${sources}
)

# no_std Rust runtime: runtime/ itself is the crate, producing a
# panic/heap/exception-free static archive fully offline (zero external
# crates). A link-time nm gate fails the build if any panic, allocator or
# unwinding symbol becomes reachable.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
find_program(PYTHON3_EXECUTABLE NAMES python3 python REQUIRED)
find_program(NM_EXECUTABLE NAMES nm llvm-nm REQUIRED)
set(RUST_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
  set(RUST_RS_TRIPLE aarch64-unknown-linux-gnu)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
  set(RUST_RS_TRIPLE riscv64gc-unknown-linux-gnu)
endif()
if(DEFINED RUST_RS_TRIPLE)
  set(RUST_RS_LIB ${RUST_RS_TARGET_DIR}/${RUST_RS_TRIPLE}/release/libbpftime_runtime_rs.a)
  set(RUST_RS_CARGO_ARGS --target ${RUST_RS_TRIPLE})
else()
  set(RUST_RS_LIB ${RUST_RS_TARGET_DIR}/release/libbpftime_runtime_rs.a)
  set(RUST_RS_CARGO_ARGS "")
endif()
add_custom_command(
  OUTPUT ${RUST_RS_LIB}
  COMMAND ${CARGO_EXECUTABLE} build --release --offline ${RUST_RS_CARGO_ARGS}
          --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml
          --target-dir ${RUST_RS_TARGET_DIR}
  COMMAND ${CMAKE_COMMAND} -DAR=${CMAKE_AR} -DLIB=${RUST_RS_LIB}
          -P ${CMAKE_CURRENT_SOURCE_DIR}/strip_overflow_intrinsics.cmake
  COMMAND ${CMAKE_COMMAND} -E env NM=${NM_EXECUTABLE} ${PYTHON3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.py ${RUST_RS_LIB}
  DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml
    ${CMAKE_CURRENT_SOURCE_DIR}/src/lib.rs
    ${CMAKE_CURRENT_SOURCE_DIR}/src/shm_atomic.rs
    ${CMAKE_CURRENT_SOURCE_DIR}/src/misc_maps.rs
    ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.py
    ${CMAKE_CURRENT_SOURCE_DIR}/strip_overflow_intrinsics.cmake
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Building no_std Rust runtime (offline) and running the symbol gate"
  VERBATIM
)
add_custom_target(bpftime_runtime_rs ALL DEPENDS ${RUST_RS_LIB})
target_link_libraries(${PROJECT_NAME} PRIVATE ${RUST_RS_LIB})
add_dependencies(${PROJECT_NAME} bpftime_runtime_rs)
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

# --- Panic-free no_std Rust runtime: zero external crates, 100% offline ---
# runtime/ itself is the Rust crate (Cargo.toml + src/*.rs); cargo emits the
# static archive into the build dir so the source tree stays free of build
# artifacts. The nm -u gate in check_symbols.py fails the build on any panic,
# heap-allocator, or C++ exception symbol pulled into the archive.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
find_program(PYTHON_EXECUTABLE NAMES python3 python REQUIRED)
set(RUST_RS_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(RUST_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
set(RUST_RS_TARGET_TRIPLE "")
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    set(RUST_RS_TARGET_TRIPLE "aarch64-unknown-linux-gnu")
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(riscv64|riscv64gc)")
    set(RUST_RS_TARGET_TRIPLE "riscv64gc-unknown-linux-gnu")
  endif()
endif()
if(RUST_RS_TARGET_TRIPLE)
  set(RUST_RS_TARGET_FLAG --target ${RUST_RS_TARGET_TRIPLE})
  set(RUST_RS_ARCHIVE
    ${RUST_RS_TARGET_DIR}/${RUST_RS_TARGET_TRIPLE}/release/libbpftime_runtime_rs.a)
else()
  set(RUST_RS_TARGET_FLAG "")
  set(RUST_RS_ARCHIVE ${RUST_RS_TARGET_DIR}/release/libbpftime_runtime_rs.a)
endif()
set(RUST_RS_SOURCES
  ${RUST_RS_DIR}/Cargo.toml
  ${RUST_RS_DIR}/src/lib.rs
  ${RUST_RS_DIR}/src/shm_atomic.rs
  ${RUST_RS_DIR}/src/array_map.rs)
add_custom_command(
  OUTPUT ${RUST_RS_ARCHIVE}
  COMMAND ${CARGO_EXECUTABLE} build --release --offline ${RUST_RS_TARGET_FLAG}
          --manifest-path ${RUST_RS_DIR}/Cargo.toml
          --target-dir ${RUST_RS_TARGET_DIR}
  COMMAND ${PYTHON_EXECUTABLE} ${RUST_RS_DIR}/check_symbols.py ${RUST_RS_ARCHIVE}
  DEPENDS ${RUST_RS_SOURCES}
  COMMENT "Building no_std Rust runtime offline and gating undefined symbols"
  VERBATIM USES_TERMINAL)
add_custom_target(bpftime_runtime_rs DEPENDS ${RUST_RS_ARCHIVE})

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

# ---------------------------------------------------------------------------
# Panic-free no_std Rust runtime crate (Cargo.toml at this directory's
# root). Zero external crates, so the build is fully offline. A link-time
# gate (check_symbols.py) fails the build if the archive ever pulls in
# panics, the allocator, exceptions, unwinding or abort. Cross-compilation
# selects the matching rustc target triple.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)

set(RUST_RUNTIME_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
set(RUST_RUNTIME_CARGO_TARGET_ARGS "")
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    set(RUST_RUNTIME_TARGET_TRIPLE aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    set(RUST_RUNTIME_TARGET_TRIPLE riscv64gc-unknown-linux-gnu)
  endif()
  if(DEFINED RUST_RUNTIME_TARGET_TRIPLE)
    set(RUST_RUNTIME_CARGO_TARGET_ARGS --target ${RUST_RUNTIME_TARGET_TRIPLE})
    set(RUST_RUNTIME_ARCHIVE
      ${RUST_RUNTIME_TARGET_DIR}/${RUST_RUNTIME_TARGET_TRIPLE}/release/libbpftime_runtime_rs.a)
  endif()
endif()
if(NOT DEFINED RUST_RUNTIME_ARCHIVE)
  set(RUST_RUNTIME_ARCHIVE ${RUST_RUNTIME_TARGET_DIR}/release/libbpftime_runtime_rs.a)
endif()

file(GLOB RUST_RUNTIME_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.rs)

add_custom_command(
  OUTPUT ${RUST_RUNTIME_ARCHIVE}
  COMMAND ${CARGO_EXECUTABLE} build --release --offline
          --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml
          --target-dir ${RUST_RUNTIME_TARGET_DIR}
          ${RUST_RUNTIME_CARGO_TARGET_ARGS}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.py ${RUST_RUNTIME_ARCHIVE}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml ${RUST_RUNTIME_SOURCES}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Building panic-free no_std Rust runtime (libbpftime_runtime_rs.a)"
  VERBATIM
  USES_TERMINAL
)
add_custom_target(bpftime_runtime_rs_build DEPENDS ${RUST_RUNTIME_ARCHIVE})

add_library(bpftime_runtime_rs STATIC IMPORTED GLOBAL)
set_target_properties(bpftime_runtime_rs PROPERTIES
  IMPORTED_LOCATION ${RUST_RUNTIME_ARCHIVE})
add_dependencies(bpftime_runtime_rs bpftime_runtime_rs_build)

target_link_libraries(${PROJECT_NAME} PUBLIC bpftime_runtime_rs)
# Attach backends (trap/frida) sit behind base_attach_impl virtuals, so the
# core links no concrete backend and sets no backend-availability macro.

if(UNIX AND NOT APPLE)
  target_link_libraries(${PROJECT_NAME} PUBLIC ${CMAKE_DL_LIBS})
  # glibc before 2.34 keeps shm_open/shm_unlink (used by the shared-memory
  # runtime) in librt; newer glibc and Darwin libSystem export them from libc.
  target_link_libraries(${PROJECT_NAME} PUBLIC rt)
endif()


# The GPU map and CUDA attach sources live under attach/nv_attach_impl.
# Linking that backend pulls in its CUDA includes/libraries transitively and
# registers the GPU map ops and attach hooks via whole-archive constructors.
if(${BPFTIME_ENABLE_CUDA_ATTACH})
  target_link_libraries(${PROJECT_NAME} PUBLIC bpftime_nv_attach_impl)
  target_compile_definitions(${PROJECT_NAME} PUBLIC BPFTIME_ENABLE_CUDA_ATTACH=1)
  add_dependencies(${PROJECT_NAME} bpftime_vm_compat llvmbpf_vm bpftime_nv_attach_impl)
  target_link_libraries(${PROJECT_NAME} PUBLIC bpftime_vm_compat llvmbpf_vm)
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

# ---------------------------------------------------------------------------
# Panic-free no_std Rust runtime crate (Cargo.toml at this directory's
# root). Zero external crates, so the build is fully offline. A link-time
# gate (check_symbols.py) fails the build if the archive ever pulls in
# panics, the allocator, exceptions, unwinding or abort. Cross-compilation
# selects the matching rustc target triple. The target directory stays under
# the CMake build tree, so the source tree never grows a runtime/target/
# directory; the generated Cargo.lock is ignored in .gitignore.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin")
if(NOT CARGO_EXECUTABLE)
  message(FATAL_ERROR
    "cargo not found; install the Rust toolchain (.github/script/setup-rust.sh)")
endif()

set(RUST_RUNTIME_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
set(RUST_RUNTIME_CARGO_TARGET_ARGS "")
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    set(RUST_RUNTIME_TARGET_TRIPLE aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv64")
    set(RUST_RUNTIME_TARGET_TRIPLE riscv64gc-unknown-linux-gnu)
  endif()
  if(DEFINED RUST_RUNTIME_TARGET_TRIPLE)
    set(RUST_RUNTIME_CARGO_TARGET_ARGS --target ${RUST_RUNTIME_TARGET_TRIPLE})
    set(RUST_RUNTIME_ARCHIVE
      ${RUST_RUNTIME_TARGET_DIR}/${RUST_RUNTIME_TARGET_TRIPLE}/release/libbpftime_runtime_rs.a)
  endif()
endif()
if(NOT DEFINED RUST_RUNTIME_ARCHIVE)
  set(RUST_RUNTIME_ARCHIVE
    ${RUST_RUNTIME_TARGET_DIR}/release/libbpftime_runtime_rs.a)
endif()
# Expose the archive path to the top-level libbpftime.a packaging step.
set(RUST_RUNTIME_ARCHIVE ${RUST_RUNTIME_ARCHIVE} PARENT_SCOPE)

file(GLOB RUST_RUNTIME_SOURCES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.rs)

add_custom_command(
  OUTPUT ${RUST_RUNTIME_ARCHIVE}
  COMMAND ${CARGO_EXECUTABLE} build --release --offline
          --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml
          --target-dir ${RUST_RUNTIME_TARGET_DIR}
          ${RUST_RUNTIME_CARGO_TARGET_ARGS}
  COMMAND python3 ${CMAKE_CURRENT_SOURCE_DIR}/check_symbols.py
          ${RUST_RUNTIME_ARCHIVE}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml ${RUST_RUNTIME_SOURCES}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Building panic-free no_std Rust runtime (libbpftime_runtime_rs.a)"
  VERBATIM
  USES_TERMINAL
)
add_custom_target(bpftime_runtime_rs_build DEPENDS ${RUST_RUNTIME_ARCHIVE})

add_library(bpftime_runtime_rs STATIC IMPORTED GLOBAL)
set_target_properties(bpftime_runtime_rs PROPERTIES
  IMPORTED_LOCATION ${RUST_RUNTIME_ARCHIVE})
add_dependencies(bpftime_runtime_rs bpftime_runtime_rs_build)

target_link_libraries(${PROJECT_NAME} PUBLIC bpftime_runtime_rs)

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
# The core runtime links no libbpf; the kernel-user map library in
# attach/kernel_user_map_impl is the only component that does.
list(APPEND RUNTIME_LINK_LIBS -lz)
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

# The agent now builds from the top-level agent/ directory and fuzzing from
# tools/fuzz; neither subdirectory remains under runtime/.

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
