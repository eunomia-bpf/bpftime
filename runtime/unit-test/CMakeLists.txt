# Manual diagnostic: keep optional static-glibc dependencies out of normal CI.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BPFTIME_ENABLE_FRIDA
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    add_executable(bpftime-static-tls-dynamic EXCLUDE_FROM_ALL
        assets/static_workload_tls.c)
    add_executable(bpftime-static-tls-static EXCLUDE_FROM_ALL
        assets/static_workload_tls.c)
    add_library(bpftime-static-tls-payload SHARED EXCLUDE_FROM_ALL
        assets/static_workload_tls_payload.c)
    set_property(TARGET bpftime-static-tls-dynamic bpftime-static-tls-static
        bpftime-static-tls-payload PROPERTY C_STANDARD 11)
    target_link_libraries(bpftime-static-tls-dynamic PRIVATE pthread)
    target_link_libraries(bpftime-static-tls-static PRIVATE pthread)
    target_link_options(bpftime-static-tls-static PRIVATE -static)
endif()

set(TEST_SOURCES
    maps/test_external_map_ops.cpp
    maps/test_map_lock_dead_owner.cpp
    maps/test_map_syscall_semantics.cpp
    maps/test_array_map_lifetime.cpp

    test_handler_manager_bounds.cpp
    test_probe.cpp
    test_cpu_execution.cpp
    test_get_current_pid_tgid.cpp
    test_get_current_cgroup_id.cpp
    test_prandom_u32.cpp
    test_trace_printk.cpp
    test_get_stack.cpp
    test_shm_allocation_failure.cpp
    test_atomic_pid_set.cpp
    test_ringbuf_tail_wrap.cpp
    test_unregistered_helper.cpp
    test_xdp_adjust_head.cpp
    test_robust_shm_mutex.cpp

)
option(TEST_LCOV "option for lcov" OFF)
add_executable(bpftime_runtime_tests ${TEST_SOURCES})
add_executable(bpftime_attach_ops_test test_attach_ops.c)
target_link_libraries(bpftime_attach_ops_test PRIVATE runtime)
add_test(NAME bpftime_attach_ops_test COMMAND bpftime_attach_ops_test)

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_syscall_trace_attach_impl ${CMAKE_DL_LIBS})
    # The kernel-user map library supplies the strong overrides of the
    # runtime's weak entry points; it exists only in libbpf-enabled builds and
    # its PUBLIC include tree (libbpf headers, bpf_map interface) propagates.
    if(BPFTIME_BUILD_WITH_LIBBPF)
        target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_kernel_user_map_impl)
        if(NOT CMAKE_CROSSCOMPILING)
            add_library(bpftime_map_replay STATIC ../../tools/fuzz/map_ops_fuzzer.cpp)
            target_link_libraries(bpftime_map_replay PRIVATE bpftime_rust_core bpftime_kernel_user_map_impl)
            target_compile_features(bpftime_map_replay PRIVATE cxx_std_20)
            set(runtime_test_command
                ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
                BPFTIME_MAP_BUILD=${CMAKE_BINARY_DIR}
                ${CARGO_EXECUTABLE} test --locked --offline --manifest-path ${RUST_RS_DIR}/Cargo.toml
                --target-dir ${RUST_RS_TARGET_DIR})
            add_test(NAME bpftime_runtime_rust_tests COMMAND ${runtime_test_command})
            # Direct executable runs in CI also build this target.
            add_custom_target(bpftime_map_tests
                COMMAND ${runtime_test_command}
                DEPENDS bpftime_map_replay
                VERBATIM)
            add_dependencies(bpftime_runtime_tests bpftime_map_tests)
        endif()
    endif()
    target_sources(bpftime_runtime_tests PRIVATE
        test_get_current_comm.cpp)
    target_link_options(bpftime_runtime_tests PRIVATE
        # Runtime unit tests require BPFTIME_BUILD_WITH_LIBBPF.
        -Wl,--wrap=btf__parse_raw
        -Wl,--wrap=malloc -Wl,--wrap=calloc -Wl,--wrap=realloc)
endif()

if(ENABLE_PROBE_READ_CHECK)
    target_compile_definitions(bpftime_runtime_tests PRIVATE ENABLE_PROBE_READ_CHECK=1)
endif()

if(ENABLE_PROBE_WRITE_CHECK)
    target_compile_definitions(bpftime_runtime_tests PRIVATE ENABLE_PROBE_WRITE_CHECK=1)
endif()

if(UNIX AND NOT APPLE)
    add_executable(bpftime-shm-allocation-test-helper
        assets/shm_allocation_test_helper.c)
    add_executable(bpftime-map-syscall-test-helper
        assets/map_syscall_test_helper.c)
    set_property(TARGET bpftime-shm-allocation-test-helper PROPERTY C_STANDARD 99)
    target_link_libraries(bpftime-shm-allocation-test-helper PRIVATE ${CMAKE_DL_LIBS})
    set_property(TARGET bpftime-map-syscall-test-helper PROPERTY C_STANDARD 99)
    add_dependencies(bpftime_runtime_tests
        bpftime-agent
        bpftime-syscall-server
        bpftime-map-syscall-test-helper
        bpftime-shm-allocation-test-helper)
    file(GENERATE
        OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shm_allocation_test_paths.hpp"
        CONTENT "#define BPFTIME_SHM_ALLOCATION_TEST_HELPER \"$<TARGET_FILE:bpftime-shm-allocation-test-helper>\"\n#define BPFTIME_MAP_SYSCALL_TEST_HELPER \"$<TARGET_FILE:bpftime-map-syscall-test-helper>\"\n#define BPFTIME_SYSCALL_SERVER_LIBRARY \"$<TARGET_FILE:bpftime-syscall-server>\"\n#define BPFTIME_AGENT_LIBRARY \"$<TARGET_FILE:bpftime-agent>\"\n")
    target_include_directories(bpftime_runtime_tests PRIVATE
        "${CMAKE_CURRENT_BINARY_DIR}")
endif()

if(${TEST_LCOV})
    target_compile_options(bpftime_runtime_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
endif()

set_property(TARGET bpftime_runtime_tests PROPERTY CXX_STANDARD 20)
if(UNIX AND NOT APPLE AND BPFTIME_LLVM_JIT)
    # ORC resolves its statically linked EH-frame registration wrappers via
    # the process symbol table (also needed by existing x86 runtime tests).
    target_link_options(bpftime_runtime_tests PRIVATE -Wl,--export-dynamic)
    target_link_options(bpftime_attach_ops_test PRIVATE -Wl,--export-dynamic)
    if(BPFTIME_ENABLE_ROCM_ATTACH)
        # HIP also loads a shared LLVM. Exported copies from our static LLVM
        # would interpose its globals and can double-free them during shutdown.
        target_link_options(bpftime_runtime_tests PRIVATE -Wl,--exclude-libs,ALL)
    endif()
endif()
add_dependencies(bpftime_runtime_tests runtime bpftime-object)
if(${TEST_LCOV})
    target_link_options(bpftime_runtime_tests PRIVATE -lgcov)
    target_link_libraries(bpftime_runtime_tests PRIVATE gcov)
endif()
target_link_libraries(bpftime_runtime_tests PRIVATE runtime bpftime-object Catch2::Catch2WithMain)

if(${ENABLE_EBPF_VERIFIER})
    target_compile_definitions(bpftime_runtime_tests PRIVATE ENABLE_EBPF_VERIFIER=1 ENABLE_BPFTIME_VERIFIER)
    target_link_libraries(bpftime_runtime_tests PRIVATE bpftime-verifier)
endif()

target_include_directories(bpftime_runtime_tests PRIVATE ${BPFTIME_RUNTIME_INCLUDE} ${BPFTIME_OBJECT_INCLUDE_DIRS} ${Catch2_INCLUDE} "${CMAKE_CURRENT_SOURCE_DIR}/../../syscall-server")
add_test(NAME bpftime_runtime_tests COMMAND bpftime_runtime_tests)

