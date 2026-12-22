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

get_directory_property(RUST_RS_TARGET_DIR DIRECTORY ../../runtime DEFINITION RUST_RS_TARGET_DIR)
add_executable(bpftime_attach_ops_test test_attach_ops.c)
target_link_libraries(bpftime_attach_ops_test PRIVATE runtime)
add_test(NAME bpftime_attach_ops_test COMMAND bpftime_attach_ops_test)

set(runtime_tests ${CMAKE_CURRENT_BINARY_DIR}/bpftime_runtime_tests)
set(test_env ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
    BPFTIME_LLVM_JIT=$<BOOL:${BPFTIME_LLVM_JIT}>)
set(test_args ${cargo_options} -p bpftime_runtime --target-dir ${RUST_RS_TARGET_DIR})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
    add_executable(bpftime-shm-allocation-test-helper
        assets/shm_allocation_test_helper.c)
    add_executable(bpftime-map-syscall-test-helper
        assets/map_syscall_test_helper.c)
    set_property(TARGET bpftime-shm-allocation-test-helper PROPERTY C_STANDARD 99)
    target_link_libraries(bpftime-shm-allocation-test-helper PRIVATE ${CMAKE_DL_LIBS})
    target_link_libraries(bpftime-map-syscall-test-helper PRIVATE pthread)
    set_property(TARGET bpftime-map-syscall-test-helper PROPERTY C_STANDARD 99)
    add_library(bpftime_map_replay STATIC ../../tools/fuzz/map_ops_fuzzer.c assets/runtime_fixture.c)
    target_link_libraries(bpftime_map_replay PRIVATE bpftime_rust_core bpftime_kernel_user_map_impl
        bpftime_syscall_trace_attach_impl)
    set(fixtures bpftime_map_replay bpftime_test_runtime bpftime-agent bpftime-syscall-server
        bpftime-shm-allocation-test-helper bpftime-map-syscall-test-helper)
    list(APPEND test_env BPFTIME_MAP_BUILD=${CMAKE_BINARY_DIR}
        SHM_HELPER=$<TARGET_FILE:bpftime-shm-allocation-test-helper>
        MAP_HELPER=$<TARGET_FILE:bpftime-map-syscall-test-helper>
        SERVER=$<TARGET_FILE:bpftime-syscall-server> AGENT=$<TARGET_FILE:bpftime-agent>
        DEFAULT_LOGGER_OUTPUT_PATH=${default_log} VERIFIER=$<BOOL:${ENABLE_EBPF_VERIFIER}>)
    # Use the existing test library for VM entry points and the native trace backend.
    set(vm_dir $<TARGET_FILE_DIR:bpftime_test_runtime>)
    list(APPEND test_link -Lnative=${vm_dir} -l bpftime_test_runtime
        -C link-arg=-Wl,-rpath,${vm_dir} -C link-arg=$<TARGET_FILE:bpftime_syscall_trace_attach_impl>
        -C link-arg=-Wl,--wrap=malloc,--wrap=calloc,--wrap=realloc)
    if(TEST_LCOV)
        list(APPEND test_link -C link-arg=-lgcov)
    endif()
elseif(CMAKE_CROSSCOMPILING)
    list(APPEND test_link -C linker=${CMAKE_C_COMPILER})
    if(CMAKE_SYSROOT)
        list(APPEND test_link -C link-arg=--sysroot=${CMAKE_SYSROOT})
    endif()
endif()
if(BPFTIME_ENABLE_ROCM_ATTACH)
    list(APPEND test_link -C link-arg=-Wl,--exclude-libs,ALL)
endif()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv")
    list(APPEND test_link -C link-arg=-latomic)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Resolve outline atomics after the native archives.
    list(APPEND test_link -C link-arg=-lgcc -C link-arg=-lc)
endif()
add_custom_target(bpftime_runtime_tests ALL
    COMMAND ${test_env} ${CARGO_EXECUTABLE} rustc ${test_args} --profile test --lib --
            ${test_link} --emit=link=${runtime_tests}
    DEPENDS ${fixtures} VERBATIM)
add_test(NAME bpftime_runtime_tests COMMAND ${runtime_tests})
if(NOT CMAKE_CROSSCOMPILING)
    add_test(NAME bpftime_runtime_rust_tests COMMAND ${CARGO_EXECUTABLE} test ${test_args})
endif()
