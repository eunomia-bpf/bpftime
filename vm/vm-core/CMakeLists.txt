if(NOT cargo_options)
  include(../../cmake/Rust.cmake)
endif()

# Emit a single native object so the runtime and VM don't link two copies
# of the Rust panic handler or compiler builtins.
set(vm_object ${CMAKE_CURRENT_BINARY_DIR}/vm.o)
add_library(bpftime_vm STATIC ${vm_object})
set_target_properties(bpftime_vm PROPERTIES LINKER_LANGUAGE C
  ADDITIONAL_CLEAN_FILES "${CMAKE_CURRENT_BINARY_DIR}/rust-target")
target_include_directories(bpftime_vm PUBLIC include)
target_link_libraries(bpftime_vm PUBLIC bpftime_vm_compat bpftime_ubpf_vm ${rust_profile})

add_custom_command(
  OUTPUT ${vm_object}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS ${CARGO_EXECUTABLE} rustc ${cargo_options} --release --crate-type staticlib -p bpftime_vm
          --target-dir ${CMAKE_CURRENT_BINARY_DIR}/rust-target
          -- --emit=obj=${vm_object}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS ${rust_workspace} Cargo.toml src/aot.rs src/elf.rs src/lib.rs src/patch.rs src/ubpf.rs
  VERBATIM)

if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(flags "-C linker=${CMAKE_C_COMPILER} -C link-arg=$<TARGET_FILE:bpftime_ubpf_vm>")
  string(APPEND flags " -C link-arg=-Wl,--wrap=ubpf_create,--wrap=ubpf_destroy -C link-arg=-lgcc -C link-arg=-lc")
  if(CMAKE_SYSROOT)
    string(APPEND flags " -C link-arg=--sysroot=${CMAKE_SYSROOT}")
  endif()
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS "RUSTFLAGS=${flags}"
      ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_vm --release --lib --features native-tests
      --target-dir ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
  add_custom_target(bpftime_ubpf_tests ALL COMMAND ${cmd} --no-run DEPENDS ubpf VERBATIM)
  # Backend counts and stderr belong to the whole process.
  add_test(NAME bpftime_ubpf_tests COMMAND ${cmd} -- --test-threads=1)
endif()
