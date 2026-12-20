# Keep resolution inside the selected backend, including single-archive builds.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
  if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    set(triple aarch64-unknown-linux-gnu)
  elseif(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(triple riscv64gc-unknown-linux-gnu)
  endif()
  if(triple)
    set(arch --target ${triple})
  endif()
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
  add_custom_command(OUTPUT ${dir}/uprobe.o
    COMMAND ${CARGO_EXECUTABLE} build --release --offline ${arch} --target-dir ${dir}
    COMMAND ${CMAKE_LINKER} -r -u get_module_base_addr -o ${dir}/uprobe.o
            ${dir}/${triple}/release/libbpftime_attach.a
    WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
    DEPENDS ../Cargo.toml ../src/lib.rs ../src/elf.rs ../src/maps.rs)
  set(uprobe_sources ../src/linux.c ${dir}/uprobe.o)
endif()
