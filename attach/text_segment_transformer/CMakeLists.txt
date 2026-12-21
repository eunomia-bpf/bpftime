set(attach_rust_backend text-segment)
set(entry bpftime_agent_main)
set(sources src/lib.rs src/executable.rs src/trampoline.rs src/x86.rs)
include(../uprobe.cmake)
set(obj ${dir}/text-segment.o)
add_custom_command(OUTPUT ${obj} APPEND
    COMMAND ${CMAKE_OBJCOPY} --wildcard
        --keep-global-symbol=__libc_start_main --keep-global-symbol=bpftime_*main
        --keep-global-symbol=bpftime_vfork_return_ip --keep-global-symbol=bpftime_syscall_dispatch_active
        --keep-global-symbol=call_orig_syscall --keep-global-symbol=syscall_hooker_*
        --keep-global-symbol=_ZN7bpftime* ${obj})

add_library(bpftime_text_segment_transformer SHARED ${obj})
add_dependencies(bpftime_text_segment_transformer FridaGum)
set_target_properties(bpftime_text_segment_transformer PROPERTIES
    LINKER_LANGUAGE C OUTPUT_NAME bpftime-agent-transformer)
target_link_options(bpftime_text_segment_transformer PRIVATE
    "LINKER:--gc-sections,--exclude-libs,libbpftime_runtime_rs.a")
target_link_libraries(bpftime_text_segment_transformer PRIVATE
    bpftime_rust_core ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a ${CMAKE_DL_LIBS})

# Check the actual shared library under LTO, including the assembly-only call (#83).
find_program(RUSTC_EXECUTABLE rustc HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
add_custom_command(OUTPUT link_check.o
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
        ${RUSTC_EXECUTABLE} ${arch} --crate-type=lib --emit=obj -O -C panic=abort
        ${CMAKE_CURRENT_SOURCE_DIR}/src/link_check.rs -o link_check.o
    DEPENDS src/link_check.rs)
add_executable(bpftime_lto_link_check link_check.o)
set_property(TARGET bpftime_lto_link_check PROPERTY LINKER_LANGUAGE C)
target_link_libraries(bpftime_lto_link_check PRIVATE bpftime_text_segment_transformer)
add_test(NAME lto_link_check COMMAND bpftime_lto_link_check)
