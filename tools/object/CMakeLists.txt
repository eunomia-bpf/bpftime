set(object_file ${CMAKE_CURRENT_BINARY_DIR}/object.o)
add_custom_command(OUTPUT ${object_file}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
          ${CARGO_EXECUTABLE} rustc --release --locked --offline ${tools_target}
          --target-dir ${CMAKE_CURRENT_BINARY_DIR}/rust-target -- --emit=obj=${object_file}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS Cargo.toml Cargo.lock src/lib.rs VERBATIM)
add_library(bpftime-object STATIC ${object_file})
set_target_properties(bpftime-object PROPERTIES LINKER_LANGUAGE C)
add_dependencies(bpftime-object copy_headers libbpf)
target_link_libraries(bpftime-object PUBLIC ${LIBBPF_LIBRARIES} elf z)
target_include_directories(bpftime-object PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}
  ${LIBBPF_INCLUDE_DIRS}/uapi ${LIBBPF_INCLUDE_DIRS})
set(BPFTIME_OBJECT_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)
