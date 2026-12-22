# Standalone ELF object loader: a userspace libelf/libbpf consumer grouped
# with its tooling consumers and kept outside the injected runtime tree.
if(BPFTIME_BUILD_WITH_LIBBPF)
  add_subdirectory(object)
endif()

add_subdirectory(bpftimetool)
if(BPFTIME_ENABLE_FRIDA OR BPFTIME_ENABLE_INLINE_HOOK)
  add_subdirectory(cli)
endif()
# libFuzzer harnesses live under tools/fuzz/, outside runtime/, and are only
# configured with BPFTIME_ENABLE_FUZZING=ON (requires clang, see
# cmake/StandardSettings.cmake).
if(BPFTIME_ENABLE_FUZZING)
  add_subdirectory(fuzz)
endif()
