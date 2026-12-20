# End-to-end attach tests that load real eBPF objects and drive the frida/trap
# attach implementations. Moved out of runtime/unit-test so the runtime test
# binary only keeps bpftime-internal shared-memory and helper boundaries.
set(ATTACH_EBPF_TEST_SOURCES
    test_attach_uprobe_with_ebpf_trap.cpp
    test_ufunc_register.cpp
)
if(TARGET bpftime_frida_uprobe_attach_impl)
    list(APPEND ATTACH_EBPF_TEST_SOURCES
        test_attach_filter_with_ebpf.cpp
        test_attach_uprobe_with_ebpf.cpp
        test_shm_progs_attach.cpp
        test_attach_replace.cpp
    )
endif()

if(${ENABLE_EBPF_VERIFIER} AND NOT TARGET Catch2)
    message(STATUS "Adding Catch2 by FetchContent for attach eBPF tests")
    Include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.4.0
    )
    FetchContent_MakeAvailable(Catch2)
endif()

add_executable(bpftime_attach_ebpf_tests ${ATTACH_EBPF_TEST_SOURCES})
add_dependencies(bpftime_attach_ebpf_tests Catch2 runtime bpftime-object
    spdlog::spdlog)
# Keep constructor-based VM registration, as the injected agent does. Merely
# linking the static archives lets the linker discard these unreferenced TUs.
foreach(_vm IN ITEMS llvm ubpf)
    if(TARGET bpftime_${_vm}_vm_obj)
        target_sources(bpftime_attach_ebpf_tests PRIVATE
            $<TARGET_OBJECTS:bpftime_${_vm}_vm_obj>)
        target_link_libraries(bpftime_attach_ebpf_tests PRIVATE bpftime_${_vm}_vm)
    endif()
endforeach()

# The eBPF objects exercised by these tests live next to the sources.
set(ATTACH_EBPF_PROGRAMS uprobe uprobe_trap replace filter ufunc)
foreach(current ${ATTACH_EBPF_PROGRAMS})
    set(curr_target_name bpftime_attach_ebpf_prog_${current})
    add_ebpf_program_target(${curr_target_name}
        ${CMAKE_CURRENT_SOURCE_DIR}/ebpf/${current}.bpf.c
        ${CMAKE_CURRENT_BINARY_DIR}/${current}.bpf.o)
    add_dependencies(bpftime_attach_ebpf_tests ${curr_target_name})
    string(TOUPPER ${current} current_name_upper)
    target_compile_definitions(bpftime_attach_ebpf_tests PRIVATE
        EBPF_PROGRAM_PATH_${current_name_upper}=${CMAKE_CURRENT_BINARY_DIR}/${current}.bpf.o)
endforeach()

target_link_libraries(bpftime_attach_ebpf_tests PRIVATE
    Catch2::Catch2WithMain runtime bpftime-object spdlog::spdlog)
target_include_directories(bpftime_attach_ebpf_tests PRIVATE
    ${BPFTIME_RUNTIME_INCLUDE} ${BASE_ATTACH_IMPL_INCLUDE}
    ${Catch2_INCLUDE} ${SPDLOG_INCLUDE})
if(TARGET bpftime_frida_uprobe_attach_impl)
    target_link_libraries(bpftime_attach_ebpf_tests PRIVATE
        bpftime_frida_uprobe_attach_impl)
    target_include_directories(bpftime_attach_ebpf_tests PRIVATE
        ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE})
    target_compile_definitions(bpftime_attach_ebpf_tests PRIVATE
        BPFTIME_HAVE_FRIDA_ATTACH=1)
endif()
if(TARGET bpftime_trap_uprobe_attach_impl)
    target_link_libraries(bpftime_attach_ebpf_tests PRIVATE
        bpftime_trap_uprobe_attach_impl)
    target_include_directories(bpftime_attach_ebpf_tests PRIVATE
        ${TRAP_UPROBE_ATTACH_IMPL_INCLUDE})
    target_compile_definitions(bpftime_attach_ebpf_tests PRIVATE
        BPFTIME_HAVE_TRAP_UPROBE_ATTACH=1)
endif()
set_property(TARGET bpftime_attach_ebpf_tests PROPERTY CXX_STANDARD 20)
if(UNIX AND NOT APPLE AND BPFTIME_LLVM_JIT)
    # ORC resolves its statically linked EH-frame registration wrappers via
    # the process symbol table, matching the runtime test executable.
    target_link_options(bpftime_attach_ebpf_tests PRIVATE -Wl,--export-dynamic)
endif()
add_test(NAME bpftime_attach_ebpf_tests COMMAND bpftime_attach_ebpf_tests)
