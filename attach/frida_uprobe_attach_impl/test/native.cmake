find_program(RUSTC_EXECUTABLE rustc HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(attach_test_dir ${CMAKE_CURRENT_LIST_DIR})

# Keep the native link in the existing targets so the selected backends,
# VM dependencies and cross-compilation settings follow the parent build.
function(attach_test name source)
  set(archive ${CMAKE_CURRENT_BINARY_DIR}/lib${name}.a)
  set(base ${CMAKE_CURRENT_BINARY_DIR}/test-base)
  set(libs ${base}/${rust_triple}/release)
  set(env ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS)
  if(source STREQUAL "ebpf")
    set(object_package -p bpftime-object)
    set(object_lib --extern bpftime_object=${libs}/libbpftime_object.rlib)
    set(inputs ${CMAKE_CURRENT_BINARY_DIR}/abi.rs ${CMAKE_SOURCE_DIR}/tools/object/src/lib.rs)
  endif()
  add_custom_command(OUTPUT ${archive}
    COMMAND ${env} ${cargo_build} bpftime_attach_base -p bpftime_attach_common
      ${object_package} --target-dir ${base}
    COMMAND ${env} TEST_DIR=${CMAKE_CURRENT_BINARY_DIR}
      ${RUSTC_EXECUTABLE} ${rust_target} --edition 2021 --crate-type staticlib
      -C lto -C panic=abort -C force-frame-pointers=yes -C force-unwind-tables=yes -O ${ARGN}
      --extern bpftime_attach_base=${libs}/libbpftime_attach_base.rlib
      ${object_lib} -L dependency=${libs}
      ${attach_test_dir}/${source}.rs -o ${archive}
    DEPENDS ${attach_test_dir}/${source}.rs ${attach_test_dir}/common.rs
      ${attach_test_dir}/../../common/callback.rs ${attach_test_dir}/../../base_attach_impl/lib.rs
      ${common_sources} ${rust_workspace} ${inputs}
    VERBATIM)
  add_executable(${name} ${archive})
  set_property(TARGET ${name} PROPERTY LINKER_LANGUAGE CXX)
  target_link_libraries(${name} PRIVATE ${archive} runtime)
  if(TARGET bpftime_frida_uprobe_attach_impl)
    target_link_libraries(${name} PRIVATE bpftime_frida_uprobe_attach_impl)
  endif()
  if(UNIX AND NOT APPLE AND BPFTIME_LLVM_JIT)
    target_link_options(${name} PRIVATE -Wl,--export-dynamic)
  endif()
  add_test(NAME ${name} COMMAND ${name})
endfunction()
