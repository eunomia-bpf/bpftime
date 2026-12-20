add_subdirectory(base_attach_impl)
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(ATTACH_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
set(ATTACH_RS_HEADER ${CMAKE_CURRENT_BINARY_DIR}/generated/bpftime_attach_rs.h)
if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
  set(ATTACH_RS_FLAGS --target aarch64-unknown-linux-gnu)
elseif(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
  set(ATTACH_RS_FLAGS --target riscv64gc-unknown-linux-gnu)
endif()
if(ATTACH_RS_FLAGS)
  list(GET ATTACH_RS_FLAGS 1 ATTACH_RS_TRIPLE)
  set(ATTACH_RS_ARCHIVE ${ATTACH_RS_TARGET_DIR}/${ATTACH_RS_TRIPLE}/release/libbpftime_attach_rs.a)
else()
  set(ATTACH_RS_ARCHIVE ${ATTACH_RS_TARGET_DIR}/release/libbpftime_attach_rs.a)
endif()
set(ATTACH_RS_ARCHIVE ${ATTACH_RS_ARCHIVE} PARENT_SCOPE)
file(GLOB ATTACH_RS_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/src/*.rs)
add_custom_command(OUTPUT ${ATTACH_RS_ARCHIVE} ${ATTACH_RS_HEADER}
  COMMAND ${CMAKE_COMMAND} -E env BPFTIME_RS_HEADER_OUT=${ATTACH_RS_HEADER}
    ${CARGO_EXECUTABLE} build --release --offline ${ATTACH_RS_FLAGS}
    --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml --target-dir ${ATTACH_RS_TARGET_DIR}
  DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml ${CMAKE_CURRENT_SOURCE_DIR}/build.rs ${ATTACH_RS_SOURCES}
  COMMENT "Building zero-dependency Rust attach helpers (offline)" VERBATIM USES_TERMINAL)
add_custom_target(bpftime_attach_rs_build DEPENDS ${ATTACH_RS_ARCHIVE} ${ATTACH_RS_HEADER})
add_dependencies(bpftime_base_attach_impl bpftime_attach_rs_build)
target_include_directories(bpftime_base_attach_impl INTERFACE ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(bpftime_base_attach_impl INTERFACE ${ATTACH_RS_ARCHIVE})
if(BPFTIME_ENABLE_FRIDA)
  add_subdirectory(frida_uprobe_attach_impl)
endif()
if(NOT DEFINED BPFTIME_TRAP_ATTACH_BUILD_TESTS)
  set(BPFTIME_TRAP_ATTACH_BUILD_TESTS ON)
endif()
if(UNIX AND NOT APPLE AND BPFTIME_ENABLE_TRAP_UPROBE)
  # Breakpoint based uprobe backend used where frida has no devkit (riscv64)
  add_subdirectory(trap_uprobe_attach_impl)
endif()
add_subdirectory(simple_attach_impl)
add_subdirectory(perf_event_attach_impl)
if(UNIX AND NOT APPLE AND BPFTIME_BUILD_WITH_LIBBPF)
  # The libbpf-backed kernel-user shared maps live in their own library so
  # the core runtime links no libbpf. It has no frida/capstone dependency.
  add_subdirectory(kernel_user_map_impl)
endif()
if(UNIX AND NOT APPLE)
  add_subdirectory(syscall_trace_attach_impl)
  # seccomp USER_NOTIF capture moved into syscall-server; the rootless
  # path must not pull in this attach tree (frida/capstone). See
  # runtime/README.md and attach/README.md for the dependency boundary.
  if(BPFTIME_ENABLE_FRIDA)
    add_subdirectory(text_segment_transformer)
  endif()

  if(${BPFTIME_ENABLE_CUDA_ATTACH})
    add_subdirectory(nv_attach_impl)
  endif()
  if(BPFTIME_ENABLE_ROCM_ATTACH OR BPFTIME_BUILD_LUTHIER_EXAMPLES)
    add_subdirectory(rocm_attach_impl)
  endif()
  
endif()

if(NOT MSVC)
  # Target-wide -fno-exceptions; Clang also bans exit-time destructors on verified targets.
  set(_exit_dtor_targets bpftime_frida_uprobe_attach_impl bpftime_simple_attach_impl
      bpftime_syscall_trace_attach_impl bpftime_text_segment_transformer)
  foreach(_target IN ITEMS
      bpftime_frida_uprobe_attach_impl
      bpftime_trap_uprobe_attach_impl
      bpftime_simple_attach_impl
      bpftime_perf_event_attach_impl
      # bpftime_kernel_user_map_impl keeps exceptions: its moved Boost
      # interprocess map storage was built that way inside runtime/.
      bpftime_syscall_trace_attach_impl
      bpftime_text_segment_transformer
      bpftime_nv_attach_impl
      bpftime_rocm_attach_impl)
    if(TARGET ${_target})
      target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
      if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" AND _target IN_LIST _exit_dtor_targets)
        target_compile_options(${_target} PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-Werror=exit-time-destructors>)
      endif()
    endif()
  endforeach()
endif()

# Configure after the attach backends so their available tests stay enabled.
if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF)
  if(UNIX AND NOT APPLE)
    add_subdirectory(base_attach_impl/test)
  endif()
  add_subdirectory(frida_uprobe_attach_impl/test)
endif()
