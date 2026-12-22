cmake_minimum_required(VERSION 3.15)
project(runtime)
add_library(runtime INTERFACE)
set(RUST_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
set(RUST_RS_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(RUST_RS_ARCHIVE ${RUST_RS_TARGET_DIR}/${rust_triple}/release/libbpftime_runtime_rs.a)
set(RUST_RS_HEADER ${RUST_RS_GENERATED_DIR}/bpftime_runtime_rs.h)
add_custom_command(
  OUTPUT ${RUST_RS_ARCHIVE} ${RUST_RS_HEADER} ${RUST_RS_GENERATED_DIR}/bpftime_test.h
  COMMAND ${CMAKE_COMMAND} -E make_directory ${RUST_RS_GENERATED_DIR}
  COMMAND ${CMAKE_COMMAND} -E env BPFTIME_RS_HEADER_OUT=${RUST_RS_HEADER}
          ${cargo_build} bpftime_runtime --features native-tests --target-dir ${RUST_RS_TARGET_DIR}
  DEPENDS ${rust_workspace}
  COMMENT "Building panic-free no_std Rust runtime core (offline)"
  VERBATIM USES_TERMINAL)
add_custom_target(bpftime_runtime_rs DEPENDS ${RUST_RS_ARCHIVE} ${RUST_RS_HEADER})
if(BPFTIME_BUILD_STATIC_LIB)
  install(FILES ${RUST_RS_HEADER} DESTINATION ~/.bpftime/include)
endif()
add_library(bpftime_rust_core INTERFACE)
add_dependencies(bpftime_rust_core bpftime_runtime_rs)
target_include_directories(bpftime_rust_core INTERFACE ${RUST_RS_GENERATED_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
# Only native links without std need the compiler builtins' panic fallback.
# Keep it in a separate archive member, out of the runtime object on Mach-O.
add_library(bpftime_abort_personality STATIC compat/abort_personality.c)
target_link_libraries(bpftime_rust_core INTERFACE ${RUST_RS_ARCHIVE} bpftime_abort_personality ${rust_profile})
target_compile_definitions(runtime INTERFACE BPFTIME_UBPF_JIT=1)
target_include_directories(runtime INTERFACE ../vm/include ../vm/vm-core/include ../third_party
  . ${CMAKE_CURRENT_BINARY_DIR} ${SPDLOG_INCLUDE} $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<INSTALL_INTERFACE:runtime> $<INSTALL_INTERFACE:runtime/src> $<INSTALL_INTERFACE:include>)
target_link_libraries(runtime INTERFACE bpftime_rust_core bpftime_ubpf_vm bpftime_vm_compat
  pthread m ${CMAKE_DL_LIBS} z)
if(UNIX AND NOT APPLE)
  target_link_libraries(runtime INTERFACE rt) # shm_open before glibc 2.34
endif()
if(APPLE)
  find_library(COCOA_LIBRARY Cocoa)
  find_library(FOUNDATION_LIBRARY Foundation)
  find_library(APPKIT_LIBRARY AppKit)
  find_library(COREF_LIBRARY CoreFoundation)
  find_library(RESOLV_LIBRARY resolv)
  mark_as_advanced(COCOA_LIBRARY FOUNDATION_LIBRARY APPKIT_LIBRARY COREF_LIBRARY RESOLV_LIBRARY)
  target_link_libraries(runtime INTERFACE ${COCOA_LIBRARY} ${FOUNDATION_LIBRARY} ${APPKIT_LIBRARY} ${COREF_LIBRARY} ${RESOLV_LIBRARY})
  target_include_directories(runtime BEFORE INTERFACE compat/darwin/include)
endif()

if(TEST_LCOV)
  target_compile_options(${PROJECT_NAME} INTERFACE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
  target_link_options(${PROJECT_NAME} INTERFACE -fprofile-arcs)
endif()
