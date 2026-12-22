if(TARGET bpftime_frida_uprobe_attach_impl)
    # Both backends use the same resolver. Link it exactly once.
    set(resolver bpftime_frida_uprobe_attach_impl)
else()
    uprobe_resolver()
    target_compile_definitions(bpftime_base_attach_impl INTERFACE BPFTIME_HAVE_TRAP_ATTACH=1)
endif()
attach_object(trap bpftime_trap_attach . ${ops_sources})
add_custom_command(OUTPUT ${obj} APPEND
    COMMAND ${CMAKE_OBJCOPY} --wildcard --keep-global-symbol=bpftime_trap_* ${obj})
add_library(bpftime_trap_uprobe_attach_impl STATIC ${uprobe_sources} ${obj})
set_property(TARGET bpftime_trap_uprobe_attach_impl PROPERTY LINKER_LANGUAGE CXX)
add_dependencies(bpftime_trap_uprobe_attach_impl bpftime_base_attach_impl spdlog::spdlog)

set(TRAP_UPROBE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE STRING "Include path of trap uprobe impl")

target_include_directories(bpftime_trap_uprobe_attach_impl
    PRIVATE ${SPDLOG_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/src
    PUBLIC ${TRAP_UPROBE_ATTACH_IMPL_INCLUDE} ${BASE_ATTACH_IMPL_INCLUDE})

target_link_libraries(bpftime_trap_uprobe_attach_impl PUBLIC ${resolver} bpftime_base_attach_impl spdlog::spdlog dl pthread)
# Resolve PLT entries before the first signal, including in late-loaded DSOs.
target_link_options(bpftime_trap_uprobe_attach_impl INTERFACE -Wl,-z,now)

set_property(TARGET bpftime_trap_uprobe_attach_impl PROPERTY CXX_STANDARD 20)
set_property(TARGET bpftime_trap_uprobe_attach_impl PROPERTY POSITION_INDEPENDENT_CODE ON)

if(BPFTIME_TRAP_ATTACH_BUILD_TESTS)
    add_library(bpftime_trap_late_module SHARED bindings.cc tests/audit.c)
    target_link_libraries(bpftime_trap_late_module PRIVATE bpftime_trap_uprobe_attach_impl)
    target_compile_features(bpftime_trap_late_module PRIVATE cxx_std_20)
    foreach(symbol malloc calloc realloc free _Znwm pthread_mutex_lock __tls_get_addr)
        target_link_options(bpftime_trap_late_module PRIVATE -Wl,--wrap=${symbol})
    endforeach()

    set(trap_env BPFTIME_TRAP_MODULE=$<TARGET_FILE:bpftime_trap_late_module>)
    if(rust_triple)
        string(TOUPPER "${rust_triple}" triple)
        string(REPLACE "-" "_" triple "${triple}")
        list(APPEND trap_env CARGO_TARGET_${triple}_LINKER=${CMAKE_C_COMPILER})
    endif()
    if(CMAKE_CROSSCOMPILING AND CMAKE_SYSROOT)
        list(APPEND trap_env "BPFTIME_TRAP_SYSROOT=${CMAKE_SYSROOT}"
            "BPFTIME_TRAP_LIBDIR=${CMAKE_SYSROOT}/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    endif()
    set(trap_tests ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS ${trap_env}
        ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_trap
        --target-dir ${CMAKE_CURRENT_BINARY_DIR}/tests $<$<CONFIG:Release>:--release>)
    add_custom_target(bpftime_trap_uprobe_attach_tests ALL
        COMMAND ${trap_tests} --no-run
        DEPENDS bpftime_trap_late_module COMMAND_EXPAND_LISTS VERBATIM)
    add_test(NAME bpftime_trap_uprobe_attach_tests COMMAND ${trap_tests} --lib --test api_test -- --test-threads=1 COMMAND_EXPAND_LISTS)
    add_test(NAME bpftime_trap_late_injection COMMAND ${trap_tests} --test late_test COMMAND_EXPAND_LISTS)
    set_tests_properties(bpftime_trap_late_injection PROPERTIES TIMEOUT 30)
endif()
