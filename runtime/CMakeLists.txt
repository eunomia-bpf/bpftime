cmake_minimum_required(VERSION 3.15)
project(runtime)
add_library(runtime INTERFACE)
# --- Panic-free no_std Rust runtime core: zero external crates, offline ---
# runtime/ is itself the Rust crate (Cargo.toml + src/); cargo emits the
# static archive into the build dir and build.rs generates the C ABI header
# next to it, so the source tree carries no hand-written header or symbol
# script. no_std, no alloc and panic = "abort" in Cargo.toml plus the crate
# panic handler enforce the panic/allocator restrictions natively.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(RUST_RS_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(RUST_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
set(RUST_RS_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
  set(RUST_RS_TARGET_TRIPLE aarch64-unknown-linux-gnu)
elseif(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
  set(RUST_RS_TARGET_TRIPLE riscv64gc-unknown-linux-gnu)
endif()
if(RUST_RS_TARGET_TRIPLE)
  set(RUST_RS_TARGET_FLAG --target ${RUST_RS_TARGET_TRIPLE})
  set(RUST_RS_ARCHIVE
    ${RUST_RS_TARGET_DIR}/${RUST_RS_TARGET_TRIPLE}/release/libbpftime_runtime_rs.a)
else()
  set(RUST_RS_ARCHIVE ${RUST_RS_TARGET_DIR}/release/libbpftime_runtime_rs.a)
endif()
set(RUST_RS_HEADER ${RUST_RS_GENERATED_DIR}/bpftime_runtime_rs.h)
# Restrict the no_std library itself (not build.rs or any host target): an
# explicit extern location denies direct use of the sysroot alloc crate.
set(RUST_RS_ALLOC_GUARD)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(RUST_RS_ALLOC_GUARD -- --extern "alloc=${CMAKE_CURRENT_BINARY_DIR}/libbpftime_alloc_forbidden.rlib")
endif()
file(GLOB_RECURSE RUST_RS_SOURCES CONFIGURE_DEPENDS ${RUST_RS_DIR}/src/*.rs)
add_custom_command(
  OUTPUT ${RUST_RS_ARCHIVE} ${RUST_RS_HEADER}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${RUST_RS_GENERATED_DIR}
  COMMAND ${CMAKE_COMMAND} -E env BPFTIME_LLVM_JIT=$<BOOL:${BPFTIME_LLVM_JIT}> BPFTIME_RS_HEADER_OUT=${RUST_RS_HEADER}
          ${CARGO_EXECUTABLE} rustc -j16 --lib --release --offline ${RUST_RS_TARGET_FLAG}
          --manifest-path ${RUST_RS_DIR}/Cargo.toml --target-dir ${RUST_RS_TARGET_DIR}
          ${RUST_RS_ALLOC_GUARD}
  DEPENDS ${CMAKE_CURRENT_LIST_FILE} ${RUST_RS_DIR}/Cargo.toml ${RUST_RS_DIR}/build.rs ${RUST_RS_SOURCES}
  COMMENT "Building panic-free no_std Rust runtime core (offline)"
  VERBATIM USES_TERMINAL)
add_custom_target(bpftime_runtime_rs DEPENDS ${RUST_RS_ARCHIVE} ${RUST_RS_HEADER})
if(BPFTIME_BUILD_STATIC_LIB)
  install(FILES ${RUST_RS_HEADER} DESTINATION ~/.bpftime/include)
endif()
if(${BPFTIME_LLVM_JIT})
  target_compile_definitions(${PROJECT_NAME} INTERFACE BPFTIME_LLVM_JIT=1)
else()
  target_compile_definitions(${PROJECT_NAME} INTERFACE DEFAULT_VM_NAME="ubpf")
endif()
if(${BPFTIME_UBPF_JIT})
  target_compile_definitions(${PROJECT_NAME} INTERFACE BPFTIME_UBPF_JIT=1)
endif()


target_include_directories(${PROJECT_NAME}
  INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/../vm/include
  ${CMAKE_CURRENT_BINARY_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/../third_party
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${SPDLOG_INCLUDE}
)

# The runtime's Rust archive now calls the VM, so link it first.
add_library(bpftime_rust_core INTERFACE)
add_dependencies(bpftime_rust_core bpftime_runtime_rs)
target_include_directories(bpftime_rust_core INTERFACE ${RUST_RS_GENERATED_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
# Only native links without std need the compiler builtins' panic fallback.
# Keep it in a separate archive member, out of the runtime object on Mach-O.
add_library(bpftime_abort_personality STATIC compat/abort_personality.c)
target_link_libraries(bpftime_rust_core INTERFACE ${RUST_RS_ARCHIVE} bpftime_abort_personality)
target_link_libraries(${PROJECT_NAME} INTERFACE bpftime_rust_core bpftime_vm)
if(UNIX AND NOT APPLE)
  target_link_libraries(${PROJECT_NAME} INTERFACE ${CMAKE_DL_LIBS})
  # glibc before 2.34 keeps shm_open/shm_unlink (used by the shared-memory
  # runtime) in librt; newer glibc and Darwin libSystem export them from libc.
  target_link_libraries(${PROJECT_NAME} INTERFACE rt)
endif()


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
  target_include_directories(${PROJECT_NAME} BEFORE INTERFACE
			     ${CMAKE_CURRENT_SOURCE_DIR}/compat/darwin/include)
endif()

set(RUNTIME_LINK_LIBS
  -lpthread -lm -ldl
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
target_link_libraries(${PROJECT_NAME} INTERFACE ${RUNTIME_LINK_LIBS})
target_include_directories(${PROJECT_NAME} INTERFACE ${RUNTIME_INCLUDE_DIRS})

set(BPFTIME_RUNTIME_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/src)

#
# Unit testing setup
#
if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF)
  enable_testing()
  message(STATUS "Build unit tests for the runtime. Tests should always be found in the unit-test folder\n")
  add_subdirectory(unit-test)
endif()

if(${TEST_LCOV})
  target_compile_options(${PROJECT_NAME} INTERFACE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
  target_link_options(${PROJECT_NAME} INTERFACE -fprofile-arcs)
endif()
