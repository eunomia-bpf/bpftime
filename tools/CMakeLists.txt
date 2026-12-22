# Standalone ELF object loader: a userspace libelf/libbpf consumer grouped
# with its tooling consumers and kept outside the injected runtime tree.
if(BPFTIME_BUILD_WITH_LIBBPF)
  add_subdirectory(object)
endif()

# Both executables already contain the runtime. Link only its native dependencies.
get_directory_property(runtime_sources DIRECTORY ../runtime DEFINITION RUST_RS_SOURCES)
list(APPEND runtime_sources ${rust_root}/runtime/Cargo.toml ${rust_root}/runtime/build.rs)
get_target_property(tool_libs runtime INTERFACE_LINK_LIBRARIES)
list(REMOVE_ITEM tool_libs bpftime_rust_core)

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
