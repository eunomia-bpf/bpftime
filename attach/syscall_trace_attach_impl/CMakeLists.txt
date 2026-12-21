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

option(TEST_LCOV "option for lcov" OFF)
add_executable(bpftime_syscall_trace_attach_tests
    test/test_private_data_parsing.cpp test/test_syscall_dispatch.cpp)
target_link_libraries(bpftime_syscall_trace_attach_tests PRIVATE
    Catch2::Catch2WithMain bpftime_syscall_trace_attach_impl)
set_property(TARGET bpftime_syscall_trace_attach_tests PROPERTY CXX_STANDARD 20)
if(TEST_LCOV)
    target_compile_options(bpftime_syscall_trace_attach_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
    target_link_libraries(bpftime_syscall_trace_attach_tests PRIVATE gcov)
endif()

add_test(NAME bpftime_syscall_trace_attach_tests COMMAND bpftime_syscall_trace_attach_tests)
