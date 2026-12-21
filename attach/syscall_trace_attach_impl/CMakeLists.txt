attach_object(syscall_trace bpftime_trace_dispatch . ${common_sources} ${ops_sources}
    ../common/callback.rs ../../cmake/generate_syscall_id_table.sh)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_custom_command(OUTPUT ${obj} APPEND
        COMMAND ${CMAKE_OBJCOPY} --wildcard --keep-global-symbol=bpftime_trace_*
            --keep-global-symbol=_bpftime__* --keep-global-symbol=global_syscall_trace_attach_impl
            --keep-global-symbol=global_orig_syscall --keep-global-symbol=install_syscall_hook
            --keep-global-symbol=syscall_callback ${obj})
endif()

add_library(bpftime_syscall_trace_attach_impl STATIC ${obj})
set_property(TARGET bpftime_syscall_trace_attach_impl PROPERTY LINKER_LANGUAGE CXX)
target_include_directories(bpftime_syscall_trace_attach_impl INTERFACE include ../../runtime/include
    ${CMAKE_BINARY_DIR}/runtime/generated)
add_dependencies(bpftime_syscall_trace_attach_impl bpftime_runtime_rs)
target_link_libraries(bpftime_syscall_trace_attach_impl INTERFACE bpftime_base_attach_impl)

if(BPFTIME_ENABLE_UNIT_TESTING AND NOT CMAKE_CROSSCOMPILING)
  set(cmd ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_syscall_trace --target-dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
  add_custom_target(bpftime_syscall_trace_attach_tests ALL COMMAND ${cmd} --no-run VERBATIM)
  add_test(NAME bpftime_syscall_trace_attach_tests COMMAND ${cmd})
endif()
