find_package(Boost REQUIRED)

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
    maps/test_per_cpu_hash.cpp
    maps/test_shm_hash_maps.cpp
    maps/test_external_map_ops.cpp
    maps/test_fix_hash_map.cpp
    maps/test_bloom_filter_map.cpp
    maps/test_hash_table_concurrent.cpp
    maps/test_map_in_map_bounds.cpp
    maps/test_stack_trace_map.cpp
    maps/test_ringbuf_map.cpp
    maps/test_ringbuf_reserve.cpp
    maps/test_lpm_trie_inline_value.cpp
    maps/test_lpm_trie_lockfree.cpp
    maps/test_map_lock_dead_owner.cpp

    maps/test_lru_hash_map.cpp
    maps/test_map_flags_enforcement.cpp
    maps/test_map_helper_errno.cpp
    maps/test_map_syscall_semantics.cpp
    maps/test_array_get_next_key.cpp
    maps/test_array_map_lifetime.cpp
    maps/test_map_ops_fuzzer_replay.cpp
    # The libFuzzer entry point, replayed by test_map_ops_fuzzer_replay.cpp.
    ../../tools/fuzz/map_ops_fuzzer.cpp

    test_handler_manager_bounds.cpp
    test_probe.cpp
    test_process_filter.cpp
    test_cpu_execution.cpp
    test_get_current_pid_tgid.cpp
    test_get_current_cgroup_id.cpp
    test_prandom_u32.cpp
    test_trace_printk.cpp
    test_get_stack.cpp
    test_shm_allocation_failure.cpp
    test_atomic_pid_set.cpp
    test_shm_type_safety.cpp
    test_software_perf_event.cpp
    test_ringbuf_tail_wrap.cpp
    test_unregistered_helper.cpp
    test_xdp_adjust_head.cpp
    test_synthetic_kallsyms.cpp
    test_system_analysis_ptregs.cpp
    test_attach_failures.cpp
    test_robust_shm_mutex.cpp

    attach_with_ebpf/test_attach_uprobe_with_ebpf_trap.cpp
    attach_with_ebpf/test_ufunc_register.cpp

    tailcall/test_user_to_kernel_tailcall.cpp
    tailcall/test_user_to_user_tailcall.cpp
    tailcall/test_prog_array_thread_local.cpp
    tailcall/test_async_tailcall.cpp

)
# These tests instantiate attach::frida_attach_impl directly, so they only
# build when the frida backend is available (it is off on riscv64).
if(BPFTIME_ENABLE_FRIDA)
    list(APPEND TEST_SOURCES
        attach_with_ebpf/test_attach_filter_with_ebpf.cpp
        attach_with_ebpf/test_attach_uprobe_with_ebpf.cpp
        attach_with_ebpf/test_shm_progs_attach.cpp
        attach_with_ebpf/test_attach_replace.cpp
    )
endif()
option(TEST_LCOV "option for lcov" OFF)
add_executable(bpftime_runtime_tests ${TEST_SOURCES})
# Keep constructor-based VM registration, as the injected agent does. Merely
# linking the static archives lets the linker discard these unreferenced TUs.
foreach(_vm IN ITEMS llvm ubpf)
    if(TARGET bpftime_${_vm}_vm_obj)
        target_sources(bpftime_runtime_tests PRIVATE
            $<TARGET_OBJECTS:bpftime_${_vm}_vm_obj>)
        # vm-core no longer links a concrete backend, so each embedded compat
        # object pulls its own archive (libubpf.a / the LLVM libs).
        target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_${_vm}_vm)
    endif()
endforeach()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    target_sources(bpftime_runtime_tests PRIVATE
        ../../syscall-server/local_epoll.cpp
        ../../syscall-server/syscall_server_utils.cpp
        ../../syscall-server/syscall_context.cpp
        ../../syscall-server/rootless_map_files.cpp)
    target_include_directories(bpftime_runtime_tests PRIVATE ../../syscall-server)
    target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_syscall_trace_attach_impl bpftime_perf_event_attach_impl ${CMAKE_DL_LIBS})
    # The kernel-user map library supplies the strong overrides of the
    # runtime's weak entry points; it exists only in libbpf-enabled builds and
    # its PUBLIC include tree (libbpf headers, bpf_map interface) propagates.
    if(BPFTIME_BUILD_WITH_LIBBPF)
        target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_kernel_user_map_impl)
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

if(ENABLE_EBPF_VERIFIER)
    target_compile_definitions(bpftime_runtime_tests PRIVATE ENABLE_EBPF_VERIFIER=1)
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
    if(BPFTIME_ENABLE_ROCM_ATTACH)
        # HIP also loads a shared LLVM. Exported copies from our static LLVM
        # would interpose its globals and can double-free them during shutdown.
        target_link_options(bpftime_runtime_tests PRIVATE -Wl,--exclude-libs,ALL)
    endif()
endif()
add_dependencies(bpftime_runtime_tests runtime bpftime-object)
if(TARGET bpftime_frida_uprobe_attach_impl)
    target_compile_definitions(bpftime_runtime_tests PRIVATE BPFTIME_HAVE_FRIDA_ATTACH=1)
    add_dependencies(bpftime_runtime_tests bpftime_frida_uprobe_attach_impl)
    target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_frida_uprobe_attach_impl)
    target_include_directories(bpftime_runtime_tests PRIVATE ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE})
endif()
if(TARGET bpftime_trap_uprobe_attach_impl)
    target_link_libraries(bpftime_runtime_tests PRIVATE bpftime_trap_uprobe_attach_impl)
    target_include_directories(bpftime_runtime_tests PRIVATE ${TRAP_UPROBE_ATTACH_IMPL_INCLUDE})
    target_compile_definitions(bpftime_runtime_tests PRIVATE BPFTIME_HAVE_TRAP_UPROBE_ATTACH=1)
endif()

if(${TEST_LCOV})
    target_link_options(bpftime_runtime_tests PRIVATE -lgcov)
    target_link_libraries(bpftime_runtime_tests PRIVATE runtime bpftime-object Catch2::Catch2WithMain gcov)
else()
    target_link_libraries(bpftime_runtime_tests PRIVATE runtime bpftime-object Catch2::Catch2WithMain)
endif()

if(${ENABLE_EBPF_VERIFIER})
    target_compile_definitions(bpftime_runtime_tests PRIVATE ENABLE_BPFTIME_VERIFIER)
    target_link_libraries(bpftime_runtime_tests PRIVATE bpftime-verifier)
endif()

target_include_directories(bpftime_runtime_tests PRIVATE ${BPFTIME_RUNTIME_INCLUDE} ${BPFTIME_OBJECT_INCLUDE_DIRS} ${Catch2_INCLUDE} ${Boost_INCLUDE} "${CMAKE_CURRENT_SOURCE_DIR}/../../syscall-server")
add_test(NAME bpftime_runtime_tests COMMAND bpftime_runtime_tests)

# These are necessary ebpf program required by the test
set(used_ebpf_programs
    uprobe
    uprobe_trap
    replace
    filter
    ufunc
)

foreach(current ${used_ebpf_programs})
    set(curr_target_name bpftime_test_ebpf_prog_${current})
    add_ebpf_program_target(${curr_target_name} ${CMAKE_CURRENT_SOURCE_DIR}/assets/${current}.bpf.c ${CMAKE_CURRENT_BINARY_DIR}/${current}.bpf.o)
    add_dependencies(bpftime_runtime_tests ${curr_target_name})
    string(TOUPPER ${current} current_name_upper)
    target_compile_definitions(bpftime_runtime_tests PRIVATE EBPF_PROGRAM_PATH_${current_name_upper}=${CMAKE_CURRENT_BINARY_DIR}/${current}.bpf.o)
endforeach()
