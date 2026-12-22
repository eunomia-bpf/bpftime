attach_archive(frida frida_attach bpftime_frida_uprobe_attach_impl ${ops_sources} ../common/callback.rs ../common/uprobe.rs)
add_dependencies(bpftime_frida_uprobe_attach_impl FridaGum)

set(FRIDA_UPROBE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE STRING "Include path of frida uprobe impl")

target_include_directories(bpftime_frida_uprobe_attach_impl PRIVATE ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} PUBLIC ${FRIDA_GUM_INSTALL_DIR} ${BASE_ATTACH_IMPL_INCLUDE})

target_link_libraries(bpftime_frida_uprobe_attach_impl PRIVATE ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a PUBLIC dl)

if(APPLE)
  # Frida's documented Darwin link set for the static gum library:
  # Foundation/CoreFoundation frameworks plus libbsm and libresolv; propagate
  # publicly so every consumer links standalone across gum versions.
  target_link_libraries(bpftime_frida_uprobe_attach_impl PUBLIC
    "-framework Foundation" "-framework CoreFoundation" bsm resolv)
endif()

include(test/native.cmake)
attach_test(bpftime_frida_uprobe_attach_tests attach --cfg frida)
if(APPLE)
  # Darwin symbol lookup checks for an already loaded CoreFoundation with RTLD_NOLOAD.
  target_link_options(bpftime_frida_uprobe_attach_tests PRIVATE -Wl,-needed_framework,CoreFoundation)
endif()
set(fixture ${CMAKE_CURRENT_BINARY_DIR}/fixture${CMAKE_SHARED_LIBRARY_SUFFIX})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Exclude unwind sections added by the linker as well as startup objects.
  file(GENERATE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/fixture.ld
    CONTENT "SECTIONS { /DISCARD/ : { *(.eh_frame*) } } INSERT AFTER .text;\n")
  set(fixture_link -nostdlib -Wl,-T,fixture.ld)
endif()
add_custom_command(OUTPUT ${fixture}
  COMMAND ${RUSTC_EXECUTABLE} ${rust_target} --edition 2021 --crate-type lib
    --emit=obj -C panic=abort -C force-unwind-tables=no -C force-frame-pointers=no
    -C debuginfo=0 -C strip=debuginfo -O
    ${CMAKE_CURRENT_SOURCE_DIR}/test/fixture.rs -o fixture.o
  COMMAND ${CMAKE_C_COMPILER} -shared ${fixture_link} fixture.o -o ${fixture}
  DEPENDS test/fixture.rs VERBATIM)
add_custom_target(bpftime_frida_stripped_backtrace_fixture DEPENDS ${fixture})
add_dependencies(bpftime_frida_uprobe_attach_tests bpftime_frida_stripped_backtrace_fixture)
