set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
set(raw_archive ${dir}/${rust_triple}/release/libbpftime_agent.a)
set(obj ${dir}/agent.o)

# Resolve compiler builtins within this archive before linking other Rust
# backends. Keep only entry points needed by the final link.
set(exports bpftime_agent_main bpftime_agent_control injected_with_frida
    process_attach_callbacks_suppressed)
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
          BPFTIME_LINKS=${links} ${cargo_build} bpftime_agent --features linked --target-dir ${dir}
  ${localize}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS ${links} ${source} ${rust_workspace} Cargo.toml src/lib.rs src/session.rs src/loader.rs src/dlopen.rs src/ipc.rs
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

if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Give the test process its own runtime without exporting private symbols
  # from the preload library or duplicating the native link list in Rust.
  add_library(bpftime_test_runtime SHARED agent.version)
  set_target_properties(bpftime_test_runtime PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(bpftime_test_runtime PRIVATE runtime)
  target_link_options(bpftime_test_runtime PRIVATE -Wl,-u,bpftime_initialize_global_shm)
  set(features preload)
  set(fixtures bpftime-agent bpftime_test_runtime)
  if(BPFTIME_ENABLE_FRIDA AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$")
    set(features uprobes)
    target_link_libraries(bpftime_test_runtime PRIVATE bpftime_frida_uprobe_attach_impl)
    target_link_options(bpftime_test_runtime PRIVATE -Wl,-u,bpftime_frida_uprobe_register)
    add_executable(bpftime-agent-dlopen-helper test/assets/agent_dlopen_helper.c)
    target_link_libraries(bpftime-agent-dlopen-helper PRIVATE ${CMAKE_DL_LIBS})
    set_target_properties(bpftime-agent-dlopen-helper PROPERTIES BUILD_RPATH "$ORIGIN")
    add_library(bpftime-agent-dlopen-target SHARED test/assets/agent_dlopen_target.c)
    list(APPEND fixtures bpftime-agent-dlopen-helper bpftime-agent-dlopen-target)
    set(paths HELPER=$<TARGET_FILE:bpftime-agent-dlopen-helper>
              TARGET_LIB=$<TARGET_FILE:bpftime-agent-dlopen-target>)
    if(TARGET bpftime_text_segment_transformer AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
      add_executable(bpftime-transformer-pthread-key-helper test/assets/transformer_pthread_key_helper.c)
      target_link_libraries(bpftime-transformer-pthread-key-helper PRIVATE pthread)
      list(APPEND fixtures bpftime_text_segment_transformer bpftime-transformer-pthread-key-helper)
      list(APPEND paths TRANSFORMER=$<TARGET_FILE:bpftime_text_segment_transformer>
                        PTHREAD_HELPER=$<TARGET_FILE:bpftime-transformer-pthread-key-helper>)
    endif()
  endif()

  set(filter process_filter)
  if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    # The emulated shell would execute on the build host.
    set(filter process_filter_keeps_syscall_hook)
  endif()
  set(test_libs $<TARGET_FILE_DIR:bpftime_test_runtime>)
  set(test_flags "-Lnative=${test_libs} -C linker=${CMAKE_C_COMPILER} -C link-arg=-Wl,-rpath,${test_libs}")
  if(CMAKE_SYSROOT)
    string(APPEND test_flags " -C link-arg=--sysroot=${CMAKE_SYSROOT}")
  endif()
  set(test_command ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
      PRELOAD=$<TARGET_FILE:bpftime-agent> ${paths}
      "RUSTFLAGS=${test_flags}"
      ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_agent
      --target-dir ${dir} --features ${features})
  add_custom_target(bpftime_agent_tests ALL COMMAND ${test_command} --no-run
                    DEPENDS ${fixtures} VERBATIM)
  add_test(NAME bpftime_agent_tests COMMAND ${test_command} -- --test-threads=1)
  add_custom_target(bpftime_process_filter_tests
                    COMMAND ${test_command} --test preload ${filter} -- --test-threads=1
                    DEPENDS ${fixtures} VERBATIM)
endif()
