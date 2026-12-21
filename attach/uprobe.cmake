# Keep resolution inside the selected backend, including single-archive builds.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
if(APPLE)
  # Darwin resolution lives entirely in the backend crate.
  return()
elseif(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
    set(triple aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(triple riscv64gc-unknown-linux-gnu)
  endif()
  if(triple)
    set(arch --target ${triple})
  endif()
endif()
if(NOT DEFINED attach_rust_backend)
  set(attach_rust_backend uprobe)
  set(uprobe_sources ${dir}/uprobe.o)
  set(entry get_module_base_addr)
  list(APPEND sources ../src/elf.rs ../src/maps.rs)
endif()
add_custom_command(OUTPUT ${dir}/${attach_rust_backend}.o
  COMMAND ${CMAKE_COMMAND} -E make_directory ${dir}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS CC=${CMAKE_C_COMPILER}
          ${CARGO_EXECUTABLE} build --release --locked --offline ${arch} --target-dir ${dir}
          --no-default-features --features ${attach_rust_backend}
  COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,-u,${entry} -o ${dir}/${attach_rust_backend}.o
          ${dir}/${triple}/release/libbpftime_attach.a
  WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
  DEPENDS ../Cargo.toml ../Cargo.lock ../build.rs ../src/lib.rs ../src/linux.rs ../src/sys.rs ../src/ops.rs ../src/helpers.rs ../src/uprobe.rs ${sources})
