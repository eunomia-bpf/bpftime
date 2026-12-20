add_subdirectory(base_attach_impl)
if(UNIX AND NOT APPLE)
  # Tail-call / PROG_ARRAY userspace tests relocated from runtime/unit-test.
  add_subdirectory(base_attach_impl/test)
endif()
if(BPFTIME_ENABLE_FRIDA)
  add_subdirectory(frida_uprobe_attach_impl)
endif()
# Included unconditionally so the frida-independent attach tests still build
# where the frida backend is unavailable (for example riscv64); frida-only
# sources are guarded inside with if(TARGET bpftime_frida_uprobe_attach_impl).
add_subdirectory(frida_uprobe_attach_impl/test)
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
