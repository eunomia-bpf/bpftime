set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
set(raw_archive ${dir}/${rust_triple}/release/libbpftime_agent.a)
file(GLOB sources CONFIGURE_DEPENDS src/*.rs)
option(BPFTIME_AGENT_ENABLE_KERNEL_USER_MAP "Enable kernel-user shared maps in the preload library (requires libbpf)" OFF)
set(features ${attach_probe} $<$<BOOL:${BPFTIME_ENABLE_CUDA_ATTACH}>:cuda> ${attach_feature})
if(BPFTIME_AGENT_ENABLE_KERNEL_USER_MAP AND BPFTIME_BUILD_WITH_LIBBPF)
  list(APPEND features bpftime_kernel_user_map)
endif()
add_custom_command(OUTPUT ${raw_archive}
  COMMAND ${cargo_build} bpftime_agent --features "$<JOIN:${features},,>" --target-dir ${dir}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS ${rust_workspace} Cargo.toml ${sources} ${attach_sources}
  VERBATIM)
set_source_files_properties(${raw_archive} PROPERTIES EXTERNAL_OBJECT TRUE)
add_library(bpftime-agent SHARED ${raw_archive})
if(APPLE)
  target_link_options(bpftime-agent PRIVATE LINKER:-u,_bpftime_agent_main)
  foreach(symbol bpftime_agent_main bpftime_agent_control injected_with_frida process_attach_callbacks_suppressed)
    target_link_options(bpftime-agent PRIVATE LINKER:-exported_symbol,_${symbol})
  endforeach()
else()
  target_link_options(bpftime-agent PRIVATE LINKER:--undefined=bpftime_agent_main)
endif()
set_target_properties(bpftime-agent PROPERTIES LINKER_LANGUAGE CXX LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/agent.version)

if(UNIX AND NOT APPLE)
  if(NOT BPFTIME_ENABLE_CUDA_ATTACH AND NOT attach_feature)
    target_link_options(bpftime-agent PRIVATE LINKER:--gc-sections)
    # Keep the local factory even when its only call is inlined into ebpf_create.
    if(TARGET bpftime_ubpf_vm)
      target_link_options(bpftime-agent PRIVATE LINKER:--undefined=create_ubpf_vm_instance)
    endif()
  endif()
  foreach(symbol IN LISTS attach_exports)
    target_link_options(bpftime-agent PRIVATE LINKER:--undefined=${symbol})
  endforeach()
  target_link_options(bpftime-agent PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/agent.version)
endif()

if(BPFTIME_ENABLE_CUDA_ATTACH)
  target_link_options(bpftime-agent PRIVATE -Wl,--whole-archive
    "$<TARGET_FILE:bpftime_nv_attach_impl>" -Wl,--no-whole-archive)
  target_link_libraries(bpftime-agent PRIVATE bpftime_nv_attach_impl)
endif()

target_link_libraries(bpftime-agent PRIVATE ${attach_backends} bpftime_ubpf_vm bpftime_abort_personality ${rust_profile} ${CMAKE_DL_LIBS} m)
if(APPLE)
  target_link_options(bpftime-agent PRIVATE -Wl,-export_dynamic)
else()
  target_link_libraries(bpftime-agent PRIVATE pthread)
  target_link_options(bpftime-agent PRIVATE -Wl,-export-dynamic)
endif()

if(BPFTIME_ENABLE_FRIDA)
  add_dependencies(bpftime-agent FridaGum)
  target_link_libraries(bpftime-agent PRIVATE ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a)
endif()
if(BPFTIME_AGENT_ENABLE_KERNEL_USER_MAP AND BPFTIME_BUILD_WITH_LIBBPF)
  add_dependencies(bpftime-agent libbpf copy_headers)
  target_link_libraries(bpftime-agent PRIVATE ${LIBBPF_LIBRARIES} elf z)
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
    set(test_gum "-C link-arg=${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a")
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
  set(test_flags "-C linker=${CMAKE_C_COMPILER} -C link-arg=$<TARGET_FILE:bpftime_ubpf_vm> ${test_gum} -C link-arg=-lgcc -C link-arg=-lc")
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
