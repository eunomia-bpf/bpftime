find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
get_filename_component(rust_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
file(GLOB_RECURSE rust_core_sources CONFIGURE_DEPENDS ${rust_root}/runtime/src/*.rs ${rust_root}/runtime/bpf/*.rs ${rust_root}/runtime/test/*.rs ${rust_root}/vm/vm-core/src/*.rs)
set(rust_workspace ${rust_core_sources} ${rust_root}/runtime/build.rs ${rust_root}/runtime/Cargo.toml ${rust_root}/vm/vm-core/Cargo.toml ${rust_root}/Cargo.toml ${rust_root}/Cargo.lock)
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)" OR ARCH STREQUAL "aarch64")
    set(rust_triple aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(rust_triple riscv64gc-unknown-linux-gnu)
  endif()
  if(rust_triple)
    set(rust_target --target ${rust_triple})
  endif()
endif()
set(cargo_options --manifest-path ${rust_root}/Cargo.toml --locked --offline ${rust_target})
if(TEST_LCOV)
  # Append coverage after each target sets its link flags.
  list(PREPEND CARGO_EXECUTABLE sh -c
       [[RUSTFLAGS="${RUSTFLAGS:+$RUSTFLAGS }-C instrument-coverage" CARGO_PROFILE_TEST_CODEGEN_UNITS=1 exec "$@"]] --)
  # Native final links need the same profile runtime as the Rust test binaries.
  execute_process(COMMAND rustc --print target-libdir ${rust_target}
                  OUTPUT_VARIABLE rust_libdir OUTPUT_STRIP_TRAILING_WHITESPACE)
  file(GLOB profiler "${rust_libdir}/libprofiler_builtins-*.rlib")
  set(rust_profile -Wl,-u,__llvm_profile_runtime ${profiler})
  # Preserve the profile filename when localizing Rust archive symbols.
  list(APPEND CMAKE_OBJCOPY --keep-global-symbol=__llvm_profile_filename)
endif()
set(cargo_env ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS BPFTIME_LLVM_JIT=$<BOOL:${BPFTIME_LLVM_JIT}>)
set(cargo_build ${cargo_env} ${CARGO_EXECUTABLE} rustc ${cargo_options} --crate-type staticlib --release -p)

# Pull only the backend entry point and its dependencies from the static archive.
function(attach_object name entry)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
  set(obj ${dir}/${name}.o)
  if(APPLE)
    set(entry _${entry})
    set(visibility -Wl,-keep_private_externs)
  endif()
  file(GLOB sources CONFIGURE_DEPENDS src/*.rs build.rs)
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS CC=${CMAKE_C_COMPILER}
            ${cargo_build} bpftime_${name} ${archive_features} --target-dir ${dir}
    COMMAND ${CMAKE_C_COMPILER} -r -nostdlib ${visibility}
            -Wl,-u,${entry} -o ${obj}
            ${dir}/${rust_triple}/release/libbpftime_${name}.a
    DEPENDS ${rust_workspace} Cargo.toml ${sources} ${ARGN}
    VERBATIM)
  set(obj ${obj} PARENT_SCOPE)
endfunction()

function(attach_archive name entry target)
  attach_object(${name} ${entry} ${ARGN})
  add_library(${target} STATIC ${obj})
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
  target_link_libraries(${target} PUBLIC bpftime_base_attach_impl)
endfunction()
