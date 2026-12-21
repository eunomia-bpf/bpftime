get_directory_property(triple DIRECTORY ../runtime DEFINITION RUST_RS_TARGET_TRIPLE)
get_directory_property(cargo_args DIRECTORY ../runtime DEFINITION RUST_RS_TARGET_FLAG)
set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
set(raw_archive ${dir}/${triple}/release/libbpftime_agent.a)
set(obj ${dir}/agent.o)

# Resolve compiler builtins within this archive before linking other Rust
# backends. Keep only entry points needed by the final link.
set(exports bpftime_agent_main bpftime_agent_control injected_with_frida
    process_attach_callbacks_suppressed current_thread_attach_callbacks_suppressed
    current_thread_attach_callback_depth current_thread_attach_event_generation
    current_thread_attach_func_ip curr_thread_override_return_callback)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  list(APPEND exports __libc_start_main bpftime_hooked_main dlopen _bpftime__setup_syscall_trace_callback
       ${attach_exports})
endif()
if(BPFTIME_ENABLE_CUDA_ATTACH)
  set(callback fatbin)
  list(APPEND exports __cudaRegisterFatBinary)
elseif(BPFTIME_ENABLE_ROCM_ATTACH)
  set(callback profiler)
  list(APPEND exports rocprofiler_configure)
endif()

if(callback)
  set(source "${CMAKE_CURRENT_SOURCE_DIR}/src/${callback}.rs")
  set(module "#[path = \"${source}\"] mod ${callback};")
endif()
if(BPFTIME_LLVM_JIT)
  set(logger bpftime_llvm_set_logger)
endif()
set(links ${dir}/links.rs)
file(GENERATE OUTPUT ${links} CONTENT
  "backends!(${attach_register};${attach_factory};${logger});
${module}
")

if(APPLE)
  set(arch ${CMAKE_OSX_ARCHITECTURES})
  if(NOT arch)
    set(arch ${CMAKE_SYSTEM_PROCESSOR})
  endif()
  if(CMAKE_OSX_DEPLOYMENT_TARGET)
    set(min_version ${CMAKE_OSX_DEPLOYMENT_TARGET})
  elseif(arch STREQUAL "arm64")
    set(min_version 11.0)
  else()
    set(min_version 10.15)
  endif()
  execute_process(COMMAND xcrun --sdk macosx --show-sdk-version
                  OUTPUT_VARIABLE sdk_version OUTPUT_STRIP_TRAILING_WHITESPACE
                  RESULT_VARIABLE sdk_result ERROR_QUIET)
  if(NOT sdk_result STREQUAL "0" OR NOT sdk_version)
    set(sdk_version ${min_version})
  endif()
  foreach(symbol IN LISTS exports)
    list(APPEND keep -exported_symbol _${symbol})
  endforeach()
  set(localize COMMAND ${CMAKE_LINKER} -r -arch ${arch} -u _bpftime_agent_main
               -platform_version macos ${min_version} ${sdk_version}
               ${keep} -o ${obj} ${raw_archive})
else()
  list(TRANSFORM exports PREPEND "--keep-global-symbol=" OUTPUT_VARIABLE keep)
  set(localize COMMAND ${CMAKE_LINKER} -r -u bpftime_agent_main -o ${obj} ${raw_archive}
               COMMAND ${CMAKE_OBJCOPY} ${keep} ${obj})
endif()

add_custom_command(OUTPUT ${obj}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
          BPFTIME_LINKS=${links} ${CARGO_EXECUTABLE} build --release --locked --offline --features linked ${cargo_args} --target-dir ${dir}
  ${localize}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS ${links} ${source} Cargo.lock Cargo.toml src/lib.rs src/session.rs src/loader.rs src/dlopen.rs src/ipc.rs
          ${attach_base_sources}
  VERBATIM)
add_library(bpftime-agent SHARED ${obj})
set_target_properties(bpftime-agent PROPERTIES LINKER_LANGUAGE CXX LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/agent.version)

if(UNIX AND NOT APPLE)
  if(NOT BPFTIME_ENABLE_CUDA_ATTACH AND NOT BPFTIME_ENABLE_ROCM_ATTACH)
    target_link_options(bpftime-agent PRIVATE LINKER:--gc-sections)
    # Keep the local factory even when its only call is inlined into ebpf_create.
    if(TARGET bpftime_ubpf_vm)
      target_link_options(bpftime-agent PRIVATE LINKER:--undefined=create_ubpf_vm_instance)
    endif()
  endif()
  target_link_options(bpftime-agent PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/agent.version)
endif()

if(BPFTIME_ENABLE_CUDA_ATTACH)
  target_link_options(bpftime-agent PRIVATE -Wl,--whole-archive
    "$<TARGET_FILE:bpftime_nv_attach_impl>" -Wl,--no-whole-archive)
  target_link_libraries(bpftime-agent PRIVATE bpftime_nv_attach_impl)
elseif(BPFTIME_ENABLE_ROCM_ATTACH)
  target_link_libraries(bpftime-agent PRIVATE bpftime_rocm_attach_impl)
  target_link_options(bpftime-agent PRIVATE -Wl,-z,defs -Wl,-z,start-stop-visibility=hidden)
endif()

target_link_libraries(bpftime-agent PRIVATE bpftime_base_attach_impl ${attach_backends} ${CMAKE_DL_LIBS} m)
if(APPLE)
  target_link_options(bpftime-agent PRIVATE -Wl,-export_dynamic)
else()
  target_link_libraries(bpftime-agent PRIVATE pthread)
  target_link_options(bpftime-agent PRIVATE -Wl,-export-dynamic)
endif()

option(BPFTIME_AGENT_ENABLE_KERNEL_USER_MAP
  "Enable kernel-user shared maps in the preload library (requires libbpf)" OFF)
if(BPFTIME_AGENT_ENABLE_KERNEL_USER_MAP AND TARGET bpftime_kernel_user_map_impl)
  target_link_libraries(bpftime-agent PRIVATE bpftime_kernel_user_map_impl)
endif()

# Agent integration tests. The dlopen/uprobe cases instantiate the frida
# attach backend, whose compile definition and link dependency are guarded.
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(bpftime-agent-dlopen-helper
    test/assets/agent_dlopen_helper.c)
  target_link_libraries(bpftime-agent-dlopen-helper PRIVATE ${CMAKE_DL_LIBS})
  # Finds the target library next to it by bare name, as many plugins do.
  set_target_properties(bpftime-agent-dlopen-helper PROPERTIES
    BUILD_RPATH "$ORIGIN")
  add_library(bpftime-agent-dlopen-target SHARED
    test/assets/agent_dlopen_target.c)
  set_property(TARGET bpftime-agent-dlopen-target PROPERTY
    POSITION_INDEPENDENT_CODE ON)

  if(TARGET bpftime_text_segment_transformer AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    add_executable(bpftime-transformer-pthread-key-helper
      test/assets/transformer_pthread_key_helper.c)
    target_link_libraries(bpftime-transformer-pthread-key-helper PRIVATE pthread)
    set(_agent_transformer_expr "$<TARGET_FILE:bpftime_text_segment_transformer>")
    set(_transformer_pthread_helper_expr "$<TARGET_FILE:bpftime-transformer-pthread-key-helper>")
  endif()

  add_executable(bpftime_agent_tests
    test/test_agent_dlopen_uprobe.cpp test/test_process_filter.cpp)
  # Keep the in-process probe function large enough for Frida in Release.
  target_compile_options(bpftime_agent_tests PRIVATE -O0)
  if(BPFTIME_LLVM_JIT)
    target_link_options(bpftime_agent_tests PRIVATE -Wl,--export-dynamic)
  endif()

  # Match the closure of the former combined runtime test binary: the
  # always-built Linux attach impls complete the static/LLVM link closure.
  target_link_libraries(bpftime_agent_tests PRIVATE
    runtime bpftime_syscall_trace_attach_impl bpftime_perf_event_attach_impl
    Catch2::Catch2WithMain ${CMAKE_DL_LIBS})
  if(BPFTIME_ENABLE_FRIDA)
    target_compile_definitions(bpftime_agent_tests PRIVATE
      BPFTIME_HAVE_FRIDA_ATTACH=1)
    target_link_libraries(bpftime_agent_tests PRIVATE
      bpftime_frida_uprobe_attach_impl)
  endif()
  if(TARGET bpftime-verifier)
    target_link_libraries(bpftime_agent_tests PRIVATE bpftime-verifier)
  endif()
  if(TARGET bpftime_trap_uprobe_attach_impl)
    target_link_libraries(bpftime_agent_tests PRIVATE
      bpftime_trap_uprobe_attach_impl)
  endif()
  # The frida target keeps its own include tree PRIVATE, so the test that
  # includes frida headers directly names it; runtime and the trap target
  # propagate their include trees as PUBLIC usage requirements.
  target_include_directories(bpftime_agent_tests PRIVATE
    ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} ${CMAKE_CURRENT_BINARY_DIR}
    "${CMAKE_SOURCE_DIR}/third_party/libbpf/include")
  add_dependencies(bpftime_agent_tests
    bpftime-agent bpftime-agent-dlopen-helper bpftime-agent-dlopen-target)
  if(TARGET bpftime_text_segment_transformer AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    add_dependencies(bpftime_agent_tests bpftime_text_segment_transformer
      bpftime-transformer-pthread-key-helper)
  endif()
  file(GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shm_allocation_test_paths.hpp"
    CONTENT "#define BPFTIME_AGENT_TRANSFORMER_LIBRARY \"${_agent_transformer_expr}\"\n#define BPFTIME_TRANSFORMER_PTHREAD_HELPER \"${_transformer_pthread_helper_expr}\"\n#define BPFTIME_AGENT_LIBRARY \"$<TARGET_FILE:bpftime-agent>\"\n#define BPFTIME_AGENT_DLOPEN_HELPER \"$<TARGET_FILE:bpftime-agent-dlopen-helper>\"\n#define BPFTIME_AGENT_DLOPEN_TARGET_LIB \"$<TARGET_FILE:bpftime-agent-dlopen-target>\"\n")
  add_test(NAME bpftime_agent_tests COMMAND bpftime_agent_tests)
endif()
