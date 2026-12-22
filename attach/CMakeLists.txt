# Keep the standalone workspace offline. Native integration tests additionally
# link the configured VM, runtime and map hooks from this build tree.
function(attach_runtime_test target package suite)
  if(CMAKE_CROSSCOMPILING OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|aarch64|arm64)$")
    return()
  endif()
  set(libs bpftime_perf_event_attach_impl bpftime_vm bpftime_ubpf_vm)
  set(args "-Wl,--start-group -Wl,--whole-archive $<TARGET_FILE:bpftime_kernel_user_map_impl> -Wl,--no-whole-archive")
  string(APPEND args " ${CMAKE_BINARY_DIR}/runtime/rust-target/release/libbpftime_runtime_rs.a")
  foreach(lib IN LISTS libs)
    string(APPEND args " $<TARGET_FILE:${lib}>")
  endforeach()
  string(APPEND args " ${LIBBPF_LIBRARIES} -Wl,--end-group -lstdc++ -lelf -lz -lrt -lgcc -lc")
  if(TEST_LCOV)
    string(APPEND args " -lgcov")
  endif()
  set(response ${CMAKE_CURRENT_BINARY_DIR}/${suite}.rsp)
  file(GENERATE OUTPUT ${response} CONTENT "${args}")
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
      "BPFTIME_TEST_RSP=${response}" ${CARGO_EXECUTABLE} test ${cargo_options}
      -p ${package} --features native-tests --tests --target-dir ${CMAKE_CURRENT_BINARY_DIR}/tests)
  add_custom_target(${target} ALL COMMAND ${cmd} --no-run
    DEPENDS bpftime_runtime_rs bpftime_kernel_user_map_impl ${libs} VERBATIM)
  add_test(NAME ${target} COMMAND ${cmd} -- --test-threads=1)
endfunction()

add_subdirectory(base_attach_impl)
file(GLOB common_sources CONFIGURE_DEPENDS common/src/*.rs common/Cargo.toml)
set(attach_base_sources ${CMAKE_CURRENT_SOURCE_DIR}/base_attach_impl/Cargo.toml
    ${CMAKE_CURRENT_SOURCE_DIR}/base_attach_impl/lib.rs ${CMAKE_CURRENT_SOURCE_DIR}/common/callback.rs
    ${common_sources} PARENT_SCOPE)
set(ops_sources ../common/ops.rs ../common/helpers.rs)
set(resolver_sources ${common_sources} ../common/resolver.rs ../common/uprobe.rs)
function(uprobe_resolver)
  attach_object(uprobe get_module_base_addr ../uprobe ${resolver_sources})
  set(uprobe_sources ${obj} PARENT_SCOPE)
endfunction()

if(BPFTIME_ENABLE_INLINE_HOOK)
  add_subdirectory(inline_hook_attach_impl)
  set(probe inline_hook)
elseif(BPFTIME_ENABLE_FRIDA)
  add_subdirectory(frida_uprobe_attach_impl)
  set(probe frida_uprobe)
endif()
if(NOT DEFINED BPFTIME_TRAP_ATTACH_BUILD_TESTS)
  set(BPFTIME_TRAP_ATTACH_BUILD_TESTS ON)
endif()
if(UNIX AND NOT APPLE AND BPFTIME_ENABLE_TRAP_UPROBE)
  # Breakpoint based uprobe backend used where frida has no devkit (riscv64)
  add_subdirectory(trap_uprobe_attach_impl)
  if(NOT probe)
    set(probe trap_uprobe)
    set(attach_exports bpftime_trap_tls bpftime_trap_invoke PARENT_SCOPE)
  endif()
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
  list(APPEND backends bpftime_syscall_trace_attach_impl)
  # seccomp USER_NOTIF capture moved into syscall-server; the rootless
  # path must not pull in this attach tree (frida/capstone). See
  # runtime/README.md and attach/README.md for the dependency boundary.
  if(BPFTIME_ENABLE_FRIDA)
    add_subdirectory(text_segment_transformer)
  endif()

  if(BPFTIME_ENABLE_CUDA_ATTACH)
    add_subdirectory(nv_attach_impl)
    set(attach_factory bpftime_cuda_factory PARENT_SCOPE)
    target_compile_options(bpftime_nv_attach_impl PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
  endif()
endif()

if(probe)
  set(attach_register bpftime_${probe}_register PARENT_SCOPE)
  list(APPEND backends bpftime_${probe}_attach_impl)
endif()
set(attach_backends ${backends} PARENT_SCOPE)

# Configure after the attach backends so their available tests stay enabled.
if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF)
  if(UNIX AND NOT APPLE)
    add_subdirectory(base_attach_impl/test)
  endif()
  add_subdirectory(frida_uprobe_attach_impl/test)
endif()
