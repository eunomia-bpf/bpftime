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
target_link_libraries(bpftime_vm PUBLIC bpftime_vm_compat ${rust_profile})
foreach(backend IN ITEMS ubpf llvm)
  if(TARGET bpftime_${backend}_vm)
    list(APPEND vm_features --features ${backend})
    target_link_libraries(bpftime_vm PUBLIC bpftime_${backend}_vm)
  endif()
endforeach()

add_custom_command(
  OUTPUT ${vm_object}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS ${CARGO_EXECUTABLE} rustc ${cargo_options} --release -p bpftime_vm --no-default-features
          ${vm_features} --target-dir ${CMAKE_CURRENT_BINARY_DIR}/rust-target
          -- --emit=obj=${vm_object}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS ${rust_workspace} Cargo.toml src/lib.rs src/patch.rs src/ubpf.rs
  VERBATIM)
