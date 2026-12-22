find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
get_filename_component(rust_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
file(GLOB_RECURSE rust_core_sources CONFIGURE_DEPENDS ${rust_root}/runtime/src/*.rs ${rust_root}/vm/vm-core/src/*.rs)
set(rust_workspace ${rust_core_sources} ${rust_root}/runtime/build.rs ${rust_root}/runtime/Cargo.toml ${rust_root}/vm/vm-core/Cargo.toml ${rust_root}/Cargo.toml ${rust_root}/Cargo.lock)
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)" OR ARCH STREQUAL "aarch64")
    set(rust_triple aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(rust_triple riscv64gc-unknown-linux-gnu)
  endif()
endif()
if(rust_triple)
  set(rust_target --target ${rust_triple})
  string(TOUPPER "${rust_triple}" cargo_target)
  string(REPLACE "-" "_" cargo_target "${cargo_target}")
  set(cargo_linker "CARGO_TARGET_${cargo_target}_LINKER=${CMAKE_C_COMPILER}")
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
            ${cargo_build} bpftime_${name} --target-dir ${dir}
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

set(llvmbpf_dir ${rust_root}/vm/llvm-jit)
file(GLOB_RECURSE llvmbpf_sources CONFIGURE_DEPENDS
  ${llvmbpf_dir}/compiler/*.rs ${llvmbpf_dir}/compiler/*.toml)

function(add_llvmbpf_compiler)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/compiler)
  set(obj ${dir}/compiler.o)
  # Keep the compiler's standard library private when a consumer also links Rust.
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS ${cargo_linker}
      ${CARGO_EXECUTABLE} rustc --manifest-path ${llvmbpf_dir}/compiler/Cargo.toml
      --locked --offline --release ${rust_target} --crate-type staticlib --target-dir ${dir}
    COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,--gc-sections
      -Wl,-u,llvmbpf_emit_with_options,-u,llvmbpf_compiler_free -o ${obj}
      ${dir}/${rust_triple}/release/libllvmbpf_compiler.a
    # A partial link concatenates embedded bitcode into an invalid module.
    COMMAND ${CMAKE_OBJCOPY} --remove-section=.llvmbc --remove-section=.llvmcmd
      --keep-global-symbol=llvmbpf_emit_with_options
      --keep-global-symbol=llvmbpf_compiler_free ${obj}
    DEPENDS ${llvmbpf_sources} ${llvmbpf_dir}/Cargo.toml ${llvmbpf_dir}/Cargo.lock
    VERBATIM)
  add_library(llvmbpf_compiler STATIC ${obj})
  set_target_properties(llvmbpf_compiler PROPERTIES LINKER_LANGUAGE C)
  target_include_directories(llvmbpf_compiler INTERFACE ${llvmbpf_dir}/include)
endfunction()

set(verihook_dir ${rust_root}/third_party/bpftime-inline-hook)
set(verihook_engine_dir ${rust_root}/attach/inline_hook_attach_impl/engine)
file(GLOB_RECURSE verihook_sources CONFIGURE_DEPENDS
  ${verihook_dir}/core/src/*.rs ${verihook_dir}/core/Cargo.toml
  ${verihook_dir}/ffi/src/*.rs ${verihook_dir}/ffi/src/*.S
  ${verihook_dir}/ffi/build.rs ${verihook_dir}/ffi/rust/Cargo.toml)

function(add_verihook)
  if(TARGET verihook_engine)
    return()
  endif()
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/verihook)
  set(obj ${dir}/verihook.o)
  # Build the pinned C ABI staticlib via a standalone manifest so offline builds
  # without BPFTIME_ENABLE_INLINE_HOOK do not require the submodule and builds
  # with it enabled do not pull upstream dev-dependencies.
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS ${cargo_linker}
      ${CARGO_EXECUTABLE} rustc --manifest-path ${verihook_engine_dir}/Cargo.toml
      --locked --offline --release ${rust_target} --crate-type staticlib --target-dir ${dir}
    COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,--gc-sections
      -Wl,-u,ih_attach,-u,ih_detach,-u,ih_enable,-u,ih_set_leave,-u,ih_reclaim_quiescent
      -o ${obj} ${dir}/${rust_triple}/release/libbpftime_verihook_engine.a
    COMMAND ${CMAKE_OBJCOPY} --remove-section=.llvmbc --remove-section=.llvmcmd
      --keep-global-symbol=ih_attach
      --keep-global-symbol=ih_detach
      --keep-global-symbol=ih_enable
      --keep-global-symbol=ih_set_leave
      --keep-global-symbol=ih_reclaim_quiescent ${obj}
    DEPENDS ${verihook_sources} ${verihook_engine_dir}/Cargo.toml
            ${verihook_engine_dir}/Cargo.lock ${verihook_engine_dir}/lib.rs
    VERBATIM)
  add_library(verihook_engine STATIC ${obj})
  set_target_properties(verihook_engine PROPERTIES LINKER_LANGUAGE C)
endfunction()
