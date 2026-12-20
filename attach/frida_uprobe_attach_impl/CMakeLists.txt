include(../uprobe.cmake)
# Keep Gum references out of the resolver shared with the trap backend.
find_program(RUSTC rustc HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
add_custom_command(OUTPUT frida_uprobe.o
    COMMAND ${RUSTC} --edition=2021 --crate-type=lib --emit=obj -O -Cpanic=abort
            ${arch} ${CMAKE_CURRENT_SOURCE_DIR}/../src/frida_uprobe.rs -o frida_uprobe.o
    DEPENDS ../src/frida_uprobe.rs)
add_library(
    bpftime_frida_uprobe_attach_impl STATIC
    ${uprobe_sources}
    ${CMAKE_CURRENT_BINARY_DIR}/frida_uprobe.o
    src/frida_entry.c
    $<$<PLATFORM_ID:Darwin>:src/frida_attach_utils.c>
)
add_dependencies(bpftime_frida_uprobe_attach_impl FridaGum)

set(FRIDA_UPROBE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE STRING "Include path of frida uprobe impl")

target_include_directories(bpftime_frida_uprobe_attach_impl PRIVATE ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} PUBLIC ${FRIDA_GUM_INSTALL_DIR} ${BASE_ATTACH_IMPL_INCLUDE})

target_link_libraries(bpftime_frida_uprobe_attach_impl PRIVATE ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a PUBLIC bpftime_base_attach_impl dl)

if(APPLE)
  # Frida's documented Darwin link set for the static gum library:
  # Foundation/CoreFoundation frameworks plus libbsm and libresolv; propagate
  # publicly so every consumer links standalone across gum versions.
  target_link_libraries(bpftime_frida_uprobe_attach_impl PUBLIC
    "-framework Foundation" "-framework CoreFoundation" bsm resolv)
endif()

set(TEST_SOURCES
    test/test_uprobe_uretprobe.cpp
    test/test_function_address_resolve.cpp
    test/test_attach_failure_diagnostics.cpp
    test/test_filter_attach_with_override.cpp
    test/test_replace_attach_with_override.cpp
    test/test_attach_with_unified_interface.cpp
    test/test_attach_private_data_parsing.cpp
    test/test_base_attach_impl.cpp
    test/test_back_trace.cpp
    test/test_register_conversion.cpp
    test/test_short_uprobe_reclaim.cpp
)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # Moved from runtime/unit-test, where the whole target was Linux-only via
    # BPFTIME_BUILD_WITH_LIBBPF; preserve that platform coverage.
    list(APPEND TEST_SOURCES test/test_attach_failures.cpp)
endif()
option(TEST_LCOV "option for lcov" OFF)
add_library(bpftime_frida_stripped_backtrace_fixture SHARED
    test/stripped_back_trace_fixture.cpp)
target_compile_options(bpftime_frida_stripped_backtrace_fixture PRIVATE
    -O2
    -g0
    -fno-exceptions
    -fomit-frame-pointer
    -fno-asynchronous-unwind-tables
    -fno-unwind-tables
    -fno-optimize-sibling-calls)
# The empty-marker target is hand-written assembly so its first byte is
# ret (0xc3) on every GNU/Clang CET configuration; a compiled naked function
# can be prefixed with endbr64 on some GCC point releases even with
# -fcf-protection=none. Enable the assembler only where this source is built.
if(NOT APPLE
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    # Any Linux x86_64 compiler (GNU/Clang/IntelLLVM) drives a GNU-syntax
    # assembler for .S; keep this guard identical to the test's
    # defined(__linux__) && defined(__x86_64__) so the symbol is always built
    # wherever the test references it.
    enable_language(ASM)
    set(EMPTY_MARKER_ASM_SOURCE test/empty_marker_x86_64.S)
else()
    set(EMPTY_MARKER_ASM_SOURCE "")
endif()
add_executable(bpftime_frida_uprobe_attach_tests
    ${TEST_SOURCES} ${EMPTY_MARKER_ASM_SOURCE})

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_library(bpftime_frida_unmapped_dummy MODULE
        test/unmapped_dummy.cpp)
    target_compile_definitions(bpftime_frida_uprobe_attach_tests PRIVATE
        BPFTIME_FRIDA_UNMAPPED_DUMMY_PATH="$<TARGET_FILE:bpftime_frida_unmapped_dummy>")
    add_dependencies(bpftime_frida_uprobe_attach_tests bpftime_frida_unmapped_dummy)
endif()

if(TEST_LCOV)
    target_compile_options(bpftime_frida_uprobe_attach_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
    target_link_options(bpftime_frida_uprobe_attach_tests PRIVATE -lgcov)
    target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE gcov)
endif()

target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE
    Catch2::Catch2WithMain bpftime_frida_uprobe_attach_impl bpftime_frida_stripped_backtrace_fixture)
target_include_directories(bpftime_frida_uprobe_attach_tests PRIVATE
    ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} ${CMAKE_SOURCE_DIR}/runtime/unit-test)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The relocated attach-failure suite drives attach-context internals.
  target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE runtime)
  if(BPFTIME_LLVM_JIT)
    target_link_options(bpftime_frida_uprobe_attach_tests PRIVATE -Wl,--export-dynamic)
  endif()
endif()

add_test(NAME bpftime_frida_uprobe_attach_tests COMMAND bpftime_frida_uprobe_attach_tests)

set_property(TARGET bpftime_frida_uprobe_attach_tests PROPERTY CXX_STANDARD 20)
