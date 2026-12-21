# Linux only. Keep the runtime independent of libbpf and register the hooks
# from .init_array even when no consumer references a map symbol directly.
find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(out ${CMAKE_CURRENT_BINARY_DIR})
set(target_dir ${out}/rust-target)
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)" OR ARCH STREQUAL "aarch64")
    set(triple aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(triple riscv64gc-unknown-linux-gnu)
  endif()
  if(triple)
    set(target_flag --target ${triple})
  endif()
endif()

# Pull in just the two entry points and their dependencies, then localize
# compiler builtins before linking with the other Rust static libraries.
set(register bpftime_register_kernel_user_map_hooks)
set(registry bpftime_ringbuf_get)
add_custom_command(
  OUTPUT ${out}/kernel_user_map.o
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
          ${CARGO_EXECUTABLE} build --release --offline ${target_flag}
          --manifest-path ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml --target-dir ${target_dir}
  COMMAND ${CMAKE_LINKER} -r -u ${register} -u ${registry}
          ${target_dir}/${triple}/release/libbpftime_kernel_user_map.a -o ${out}/combined.o
  COMMAND ${CMAKE_OBJCOPY} --keep-global-symbol=${register} --keep-global-symbol=${registry}
          ${out}/combined.o ${out}/kernel_user_map.o
  DEPENDS Cargo.toml Cargo.lock src/lib.rs src/maps.rs src/perf.rs src/btf.rs
  VERBATIM)

add_library(bpftime_kernel_user_map_impl STATIC ${out}/kernel_user_map.o)
set_target_properties(bpftime_kernel_user_map_impl PROPERTIES LINKER_LANGUAGE C)
add_dependencies(bpftime_kernel_user_map_impl libbpf copy_headers bpftime_runtime_rs)
target_include_directories(bpftime_kernel_user_map_impl PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include ${LIBBPF_INCLUDE_DIRS}/uapi ${LIBBPF_INCLUDE_DIRS})
target_link_libraries(bpftime_kernel_user_map_impl PUBLIC bpftime_vm ${LIBBPF_LIBRARIES} -lelf -lz)
target_link_options(bpftime_kernel_user_map_impl INTERFACE
  "SHELL:-Wl,--whole-archive $<TARGET_FILE:bpftime_kernel_user_map_impl> -Wl,--no-whole-archive")
