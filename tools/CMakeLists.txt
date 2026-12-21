get_directory_property(tools_triple DIRECTORY ../runtime DEFINITION RUST_RS_TARGET_TRIPLE)
get_directory_property(tools_target DIRECTORY ../runtime DEFINITION RUST_RS_TARGET_FLAG)

# Standalone ELF object loader: a userspace libelf/libbpf consumer grouped
# with its tooling consumers and kept outside the injected runtime tree.
if(BPFTIME_BUILD_WITH_LIBBPF)
  add_subdirectory(object)
endif()

add_subdirectory(bpftimetool)
if(BPFTIME_ENABLE_FRIDA OR BPFTIME_ENABLE_INLINE_HOOK)
  add_subdirectory(cli)
endif()
if(BPFTIME_LLVM_JIT AND BPFTIME_BUILD_WITH_LIBBPF)
  message(STATUS "Using llvm-jit")
  add_subdirectory(aot)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  foreach(cli bpftimetool bpftime-cli-cpp bpftime-aot-cli)
    if(TARGET ${cli})
      target_link_libraries(${cli} PRIVATE bpftime_perf_event_attach_impl)
    endif()
  endforeach()
endif()

# libFuzzer harnesses live under tools/fuzz/, outside runtime/, and are only
# configured with BPFTIME_ENABLE_FUZZING=ON (requires clang, see
# cmake/StandardSettings.cmake).
if(BPFTIME_ENABLE_FUZZING)
  add_subdirectory(fuzz)
endif()
