# Keep the standalone workspace offline. Native integration tests additionally
# link the configured VM, runtime and map hooks from this build tree.
function(attach_runtime_test target package suite)
  if(CMAKE_CROSSCOMPILING OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|aarch64|arm64)$")
    return()
  endif()
  set(args "$<TARGET_FILE:bpftime_ubpf_vm> ${LIBBPF_LIBRARIES} -lstdc++ -lelf -lz -lrt -lgcc -lc")
  if(TEST_LCOV)
    string(APPEND args " -lgcov")
  endif()
  set(response ${CMAKE_CURRENT_BINARY_DIR}/${suite}.rsp)
  file(GENERATE OUTPUT ${response} CONTENT "${args}")
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
      "BPFTIME_TEST_RSP=${response}" ${CARGO_EXECUTABLE} test ${cargo_options}
      -p ${package} --features native-tests --tests --target-dir ${CMAKE_CURRENT_BINARY_DIR}/tests)
  add_custom_target(${target} ALL COMMAND ${cmd} --no-run
    DEPENDS libbpf ubpf VERBATIM)
  add_test(NAME ${target} COMMAND ${cmd} -- --test-threads=1)
endfunction()

add_subdirectory(base_attach_impl)
file(GLOB common_sources CONFIGURE_DEPENDS common/src/*.rs common/Cargo.toml)
set(ops_sources ../common/ops.rs)
set(resolver_sources ${common_sources} ../common/resolver.rs ../common/uprobe.rs)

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
  endif()
endif()
add_subdirectory(simple_attach_impl)
add_subdirectory(perf_event_attach_impl)
if(UNIX AND NOT APPLE)
  add_subdirectory(syscall_trace_attach_impl)
  # seccomp USER_NOTIF capture moved into syscall-server; the rootless
  # path must not pull in this attach tree (frida/capstone). See
  # runtime/README.md and attach/README.md for the dependency boundary.
  if(BPFTIME_ENABLE_FRIDA)
    add_subdirectory(text_segment_transformer)
  endif()

  if(BPFTIME_ENABLE_CUDA_ATTACH)
    add_subdirectory(nv_attach_impl)
    target_compile_options(bpftime_nv_attach_impl PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-fno-exceptions>)
  endif()
endif()

if(probe)
  string(REPLACE "_uprobe" "" probe "${probe}")
  set(attach_probe bpftime_${probe} PARENT_SCOPE)
endif()
file(GLOB_RECURSE attach_sources CONFIGURE_DEPENDS */src/*.rs */Cargo.toml base_attach_impl/lib.rs common/*.rs)
set(attach_sources ${attach_sources} PARENT_SCOPE)

# Configure after the attach backends so their available tests stay enabled.
if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF)
  if(UNIX AND NOT APPLE)
    add_subdirectory(base_attach_impl/test)
  endif()
  add_subdirectory(frida_uprobe_attach_impl/test)
endif()
