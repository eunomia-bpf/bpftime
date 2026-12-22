set(dir "${CMAKE_CURRENT_BINARY_DIR}/rust-target")
set(release "${dir}/${rust_triple}/release")
function(cli_build output action)
  add_custom_command(OUTPUT "${output}"
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS ${env}
      ${CARGO_EXECUTABLE} ${action} ${cargo_options} --release
      --target-dir "${dir}" ${ARGN}
    WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
    DEPENDS Cargo.toml ${rust_workspace} ${inputs} VERBATIM)
endfunction()
set(cli bpftime-cli-cpp)
if(attach_feature)
  list(APPEND cfg --cfg ${attach_feature})
endif()
if(BPFTIME_ENABLE_FRIDA)
  list(APPEND cfg --cfg frida)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(bootstrap "${release}/libfrida_bootstrap.so")
    set(inputs bootstrap/Cargo.toml bootstrap/lib.rs)
    cli_build("${bootstrap}" build -p frida_bootstrap)
    add_custom_target(bpftime-frida-bootstrap DEPENDS "${bootstrap}")
    set(env "BPFTIME_FRIDA_BOOTSTRAP=${bootstrap}")
  endif()
endif()

# Reuse the server's resolution of the cache variable and legacy compiler flag.
get_directory_property(default_log DIRECTORY ../../syscall-server DEFINITION default_log)
string(REGEX REPLACE "^\"(.*)\"$" "\\1" default_log "${default_log}")
list(APPEND env "DEFAULT_LOGGER_OUTPUT_PATH=${default_log}")
set(archive "${release}/libbpftime.a")
file(GLOB_RECURSE inputs CONFIGURE_DEPENDS src/*.rs)
list(APPEND inputs ${bootstrap})
list(APPEND env BPFTIME_LLVM_JIT=$<BOOL:${BPFTIME_LLVM_JIT}>)
cli_build("${archive}" rustc -p bpftime -- ${cfg})
set_source_files_properties("${archive}" PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(${cli} "${archive}")
set_target_properties(${cli} PROPERTIES OUTPUT_NAME bpftime LINKER_LANGUAGE CXX)
target_link_libraries(${cli} PRIVATE bpftime_vm_compat bpftime_ubpf_vm ${rust_profile} m ${CMAKE_DL_LIBS} $<$<PLATFORM_ID:Linux>:rt>)
install(TARGETS ${cli} CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ~/.bpftime)
if(BPFTIME_ENABLE_FRIDA)
  target_link_libraries(${cli} PRIVATE "${FRIDA_CORE_INSTALL_DIR}/libfrida-core.a")
  add_dependencies(${cli} FridaCore)
  if(APPLE)
    target_link_libraries(${cli} PRIVATE ${APPKIT_LIBRARY} ${FOUNDATION_LIBRARY} ${COREF_LIBRARY} ${RESOLV_LIBRARY})
  endif()
endif()

if(bootstrap AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  target_link_options(${cli} PRIVATE "-Wl,--wrap=ptrace")
  set(static_loader ON)
endif()

if(NOT BPFTIME_ENABLE_UNIT_TESTING OR NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
  return()
endif()

set(suite bpftime_cli_tool_tests)
add_custom_target(${suite})
add_dependencies(${suite} ${cli} bpftime-syscall-server)
set(fixtures BPFTIME_CLI_BINARY=$<TARGET_FILE:${cli}>
    BPFTIME_SYSCALL_SERVER_LIBRARY=$<TARGET_FILE:bpftime-syscall-server>)
if(BPFTIME_ENABLE_FRIDA AND TARGET bpftime-agent)
  add_dependencies(${suite} bpftime-agent)
  list(APPEND fixtures BPFTIME_AGENT_LIBRARY=$<TARGET_FILE:bpftime-agent>)
endif()
if(static_loader)
  add_subdirectory(static-loader-client)
  set(fault bpftime-static-loader-fault)
  add_library(${fault} SHARED ../tests/cli/test_static_loader_fault.c)
  set_target_properties(${fault} PROPERTIES
    OUTPUT_NAME bpftime-syscall-server
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/static-loader-fault")
  add_dependencies(${suite} bpftime-static-loader-client ${fault})
  list(APPEND fixtures BPFTIME_STATIC_LOADER_CLIENT=$<TARGET_FILE:bpftime-static-loader-client>
       BPFTIME_STATIC_LOADER_FAULT=$<TARGET_FILE_DIR:${fault}>)
endif()
add_test(NAME ${suite}
  COMMAND ${CMAKE_COMMAND} -E env ${fixtures} ${CARGO_EXECUTABLE} test --locked --offline
    --target-dir "${dir}" --test cli
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
