set(attach_rust_backend syscall-trace)
set(entry bpftime_trace_dispatch)
set(sources ../src/syscall_trace.rs ../src/syscall_table.rs ../src/syscall_ffi.rs
    ../../cmake/generate_syscall_id_table.sh)
include(../uprobe.cmake)

add_library(bpftime_syscall_trace_attach_impl STATIC
    src/syscall_trace_attach_impl.cpp ${dir}/syscall-trace.o)
set(SYSCALL_TRACE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE STRING "Include path of syscall trace impl")
target_include_directories(bpftime_syscall_trace_attach_impl PUBLIC ${SYSCALL_TRACE_ATTACH_IMPL_INCLUDE}
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include)
target_link_libraries(bpftime_syscall_trace_attach_impl PUBLIC bpftime_base_attach_impl)

set_property(TARGET bpftime_syscall_trace_attach_impl PROPERTY CXX_STANDARD 20)

set(TEST_SOURCES
    test/test_private_data_parsing.cpp
    test/test_syscall_dispatch.cpp
)
option(TEST_LCOV "option for lcov" OFF)
add_executable(bpftime_syscall_trace_attach_tests ${TEST_SOURCES})

target_link_libraries(bpftime_syscall_trace_attach_tests PRIVATE
    Catch2::Catch2WithMain bpftime_syscall_trace_attach_impl)
target_include_directories(bpftime_syscall_trace_attach_tests PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include)
if(TEST_LCOV)
    target_compile_options(bpftime_syscall_trace_attach_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
    target_link_libraries(bpftime_syscall_trace_attach_tests PRIVATE gcov)
endif()

add_test(NAME bpftime_syscall_trace_attach_tests COMMAND bpftime_syscall_trace_attach_tests)

set_property(TARGET bpftime_syscall_trace_attach_tests PROPERTY CXX_STANDARD 20)
