# Standalone ELF object loader: a userspace libelf/libbpf consumer grouped
# with its tooling consumers and kept outside the injected runtime tree.
if(BPFTIME_BUILD_WITH_LIBBPF)
  add_subdirectory(object)
endif()

add_subdirectory(bpftimetool)
if(UNIX)
  add_subdirectory(bpftime_remote_host)
endif()
if(BPFTIME_ENABLE_FRIDA)
  add_subdirectory(cli)
endif()
if(BPFTIME_LLVM_JIT AND BPFTIME_BUILD_WITH_LIBBPF)
  message(STATUS "Using llvm-jit")
  add_subdirectory(aot)
endif()
