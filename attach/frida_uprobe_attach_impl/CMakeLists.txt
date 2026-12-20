# include(../../cmake/frida.cmake)
include(../uprobe.cmake)
add_library(
    bpftime_frida_uprobe_attach_impl STATIC
    ${uprobe_sources}
    src/frida_uprobe_attach_impl.cpp
    src/frida_internal_attach_entry.cpp
    src/frida_attach_entry.cpp
    src/frida_attach_utils.cpp
    src/frida_register_conversion.cpp
)
add_dependencies(bpftime_frida_uprobe_attach_impl bpftime_base_attach_impl FridaGum spdlog::spdlog)

# Per-TU compiler gates (#1315): other frida sources still pull boost exception headers.
if(NOT MSVC)
  set(_noexcept_sources src/frida_attach_entry.cpp src/frida_register_conversion.cpp)
  set_property(SOURCE ${_noexcept_sources} APPEND PROPERTY COMPILE_OPTIONS -fno-exceptions)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE ${_noexcept_sources} APPEND PROPERTY
      COMPILE_OPTIONS -Werror=exit-time-destructors)
  endif()
endif()

set(FRIDA_UPROBE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE STRING "Include path of frida uprobe impl")

target_include_directories(bpftime_frida_uprobe_attach_impl PRIVATE ${SPDLOG_INCLUDE} ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} PUBLIC ${FRIDA_GUM_INSTALL_DIR} ${BASE_ATTACH_IMPL_INCLUDE})

target_link_libraries(bpftime_frida_uprobe_attach_impl PRIVATE ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a PUBLIC bpftime_base_attach_impl spdlog::spdlog dl)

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

if (${TEST_LCOV}) 
    target_compile_options(bpftime_frida_uprobe_attach_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
endif()

add_dependencies(bpftime_frida_uprobe_attach_tests Catch2 bpftime_frida_uprobe_attach_impl spdlog::spdlog)
if (${TEST_LCOV}) 
    target_link_options(bpftime_frida_uprobe_attach_tests PRIVATE -lgcov)
    target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE Catch2::Catch2WithMain bpftime_frida_uprobe_attach_impl bpftime_frida_stripped_backtrace_fixture spdlog::spdlog gcov)
else ()
    target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE Catch2::Catch2WithMain bpftime_frida_uprobe_attach_impl bpftime_frida_stripped_backtrace_fixture spdlog::spdlog)
endif()
target_include_directories(bpftime_frida_uprobe_attach_tests PRIVATE
    ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} ${CMAKE_SOURCE_DIR}/runtime/unit-test)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # The relocated attach-failure suite drives attach-context internals.
  target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE runtime)
  # Keep constructor-based VM registration: plain static linking discards the
  # unreferenced registration TUs needed by the BPF programs in this suite.
  foreach(_vm IN ITEMS llvm ubpf)
    if(TARGET bpftime_${_vm}_vm_obj)
      target_sources(bpftime_frida_uprobe_attach_tests PRIVATE
          $<TARGET_OBJECTS:bpftime_${_vm}_vm_obj>)
      target_link_libraries(bpftime_frida_uprobe_attach_tests PRIVATE bpftime_${_vm}_vm)
    endif()
  endforeach()
  if(BPFTIME_LLVM_JIT)
    target_link_options(bpftime_frida_uprobe_attach_tests PRIVATE -Wl,--export-dynamic)
  endif()
endif()

add_test(NAME bpftime_frida_uprobe_attach_tests COMMAND bpftime_frida_uprobe_attach_tests)

set_property(TARGET bpftime_frida_uprobe_attach_tests bpftime_frida_uprobe_attach_impl PROPERTY CXX_STANDARD 20)
