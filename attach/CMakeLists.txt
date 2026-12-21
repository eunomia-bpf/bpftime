add_subdirectory(base_attach_impl)
if(BPFTIME_ENABLE_INLINE_HOOK)
  if(BPFTIME_ENABLE_FRIDA OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
     NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$")
    message(FATAL_ERROR "inline_hook requires Linux x86-64 or AArch64 and BPFTIME_ENABLE_FRIDA=OFF")
  endif()
  add_subdirectory(inline_hook_attach_impl)
elseif(BPFTIME_ENABLE_FRIDA)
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

# Only the preload library needs to instantiate the header-only adapters.
add_library(bpftime_attach_factories STATIC base_attach_impl/factories.cpp)
target_link_libraries(bpftime_attach_factories PRIVATE bpftime_base_attach_impl runtime
    $<TARGET_NAME_IF_EXISTS:bpftime_syscall_trace_attach_impl>)
if(BPFTIME_ENABLE_FRIDA)
  target_compile_definitions(bpftime_attach_factories PRIVATE BPFTIME_HAVE_FRIDA_ATTACH=1)
  target_include_directories(bpftime_attach_factories PRIVATE ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE})
  target_link_libraries(bpftime_attach_factories PRIVATE bpftime_frida_uprobe_attach_impl)
endif()

if(NOT MSVC)
  # Target-wide -fno-exceptions; Clang also bans exit-time destructors on verified targets.
  set(_exit_dtor_targets bpftime_attach_factories bpftime_frida_uprobe_attach_impl bpftime_simple_attach_impl
      bpftime_syscall_trace_attach_impl bpftime_text_segment_transformer)
  foreach(_target IN ITEMS
      bpftime_attach_factories
      bpftime_frida_uprobe_attach_impl
      bpftime_trap_uprobe_attach_impl
      bpftime_simple_attach_impl
      bpftime_perf_event_attach_impl
      # Kernel-user map construction catches allocation failures.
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
