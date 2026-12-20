# Keep resolution inside the selected backend, including single-archive builds.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
if(APPLE)
  set(entry _${entry})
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
set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
if(NOT DEFINED attach_rust_backend)
  set(attach_rust_backend uprobe)
  set(uprobe_sources ${dir}/uprobe.o)
  if(NOT entry)
    set(entry get_module_base_addr)
  endif()
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    list(APPEND features uprobe)
    list(APPEND uprobe_sources ../src/linux.c)
    list(APPEND sources ../src/elf.rs ../src/maps.rs)
  endif()
else()
  set(features ${attach_rust_backend})
endif()
list(JOIN features "," features)
add_custom_command(OUTPUT ${dir}/${attach_rust_backend}.o
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS CC=${CMAKE_C_COMPILER}
          ${CARGO_EXECUTABLE} build --release --offline ${arch} --target-dir ${dir}
          --no-default-features --features ${features}
  COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,-u,${entry} -o ${dir}/${attach_rust_backend}.o
          ${dir}/${triple}/release/libbpftime_attach.a
  WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
  DEPENDS ../Cargo.toml ../build.rs ../src/lib.rs ${sources})
