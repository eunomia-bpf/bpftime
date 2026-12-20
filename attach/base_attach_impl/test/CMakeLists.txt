# Tail-call and PROG_ARRAY behavior moved out of runtime/unit-test: these are
# userspace attach/execution mechanics rather than generic BPF ISA contracts.
set(TAILCALL_TEST_SOURCES
    test_async_tailcall.cpp
    test_prog_array_thread_local.cpp
    test_user_to_user_tailcall.cpp
)

if(${ENABLE_EBPF_VERIFIER} AND NOT TARGET Catch2)
    message(STATUS "Adding Catch2 by FetchContent for base_attach_impl tail-call tests")
    Include(FetchContent)
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.4.0
    )
    FetchContent_MakeAvailable(Catch2)
endif()

add_executable(bpftime_tailcall_tests ${TAILCALL_TEST_SOURCES})
add_dependencies(bpftime_tailcall_tests Catch2 runtime bpftime-object
    bpftime_perf_event_attach_impl spdlog::spdlog)
# Keep constructor-based VM registration, as the injected agent does. Merely
# linking the static archives lets the linker discard these unreferenced TUs.
foreach(_vm IN ITEMS llvm ubpf)
    if(TARGET bpftime_${_vm}_vm_obj)
        target_sources(bpftime_tailcall_tests PRIVATE
            $<TARGET_OBJECTS:bpftime_${_vm}_vm_obj>)
        target_link_libraries(bpftime_tailcall_tests PRIVATE bpftime_${_vm}_vm)
    endif()
endforeach()
target_link_libraries(bpftime_tailcall_tests PRIVATE
    Catch2::Catch2WithMain runtime bpftime-object
    bpftime_perf_event_attach_impl spdlog::spdlog pthread)
target_include_directories(bpftime_tailcall_tests PRIVATE
    ${BPFTIME_RUNTIME_INCLUDE} ${PERF_EVENT_ATTACH_IMPL_INCLUDE}
    ${Catch2_INCLUDE} ${SPDLOG_INCLUDE})
set_property(TARGET bpftime_tailcall_tests PROPERTY CXX_STANDARD 20)
if(UNIX AND NOT APPLE AND BPFTIME_LLVM_JIT)
    # ORC resolves its statically linked EH-frame registration wrappers via
    # the process symbol table, matching the runtime test executable.
    target_link_options(bpftime_tailcall_tests PRIVATE -Wl,--export-dynamic)
endif()
add_test(NAME bpftime_tailcall_tests COMMAND bpftime_tailcall_tests)
