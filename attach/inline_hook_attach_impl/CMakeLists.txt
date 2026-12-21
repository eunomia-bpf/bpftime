attach_object(inline_hook bpftime_inline_hook_register . ${resolver_sources} ${ops_sources} ../common/callback.rs)
set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)

# Request only the static archive. The upstream default also links a cdylib,
# which requires a target libc and a separate cross linker.
set(hook ${CMAKE_CURRENT_SOURCE_DIR}/../../third_party/bpftime-inline-hook)
if(NOT EXISTS "${hook}/Cargo.toml")
  message(FATAL_ERROR "Initialize the third_party/bpftime-inline-hook submodule")
endif()
file(GLOB_RECURSE hook_sources CONFIGURE_DEPENDS ${hook}/core/src/* ${hook}/ffi/src/*)
# Keep the pinned source clean. The build copy needs compact static TLS
# for late loading and a mutable leave callback for shared live sites.
set(input ${dir}/hook-src)
set(layout ${CMAKE_CURRENT_SOURCE_DIR}/late-load.patch)
set(archive ${dir}/hook/${rust_triple}/release/libinline_hook.a)
add_custom_command(OUTPUT ${archive}
  COMMAND ${CMAKE_COMMAND} -E make_directory ${input}
  COMMAND ${CMAKE_COMMAND} -E copy Cargo.toml Cargo.lock ${input}
  COMMAND ${CMAKE_COMMAND} -E copy_directory .cargo ${input}/.cargo
  COMMAND ${CMAKE_COMMAND} -E create_symlink ${hook}/core ${input}/core
  COMMAND ${CMAKE_COMMAND} -E copy_directory ffi ${input}/ffi
  COMMAND patch -d ${input} -p1 --batch --fuzz=0 -i ${layout}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
          ${CARGO_EXECUTABLE} rustc --manifest-path ${input}/Cargo.toml --release --locked --offline ${rust_target}
          --target-dir ${dir}/hook -p inline-hook --crate-type staticlib
  WORKING_DIRECTORY ${hook}
  DEPENDS ${layout} ${hook_sources} ${hook}/Cargo.toml ${hook}/Cargo.lock ${hook}/ffi/build.rs
          ${hook}/ffi/Cargo.toml ${hook}/core/Cargo.toml ${hook}/.cargo/config.toml VERBATIM)

# Resolve each archive's builtins before combining them (especially on arm64).
set(engine ${dir}/engine.o)
add_custom_command(OUTPUT ${obj} APPEND
  COMMAND ${CMAKE_OBJCOPY} --wildcard --keep-global-symbol=bpftime_inline_hook_* ${obj})
add_custom_command(OUTPUT ${engine}
  COMMAND ${CMAKE_LINKER} -r -u ih_attach -o ${engine} ${archive}
  COMMAND ${CMAKE_OBJCOPY} --keep-global-symbol=ih_attach --keep-global-symbol=ih_enable
          --keep-global-symbol=ih_detach --keep-global-symbol=ih_set_leave
          --keep-global-symbol=ih_reclaim_quiescent ${engine}
  DEPENDS ${archive} VERBATIM)
add_library(bpftime_inline_hook_attach_impl STATIC ${obj} ${engine})
set_target_properties(bpftime_inline_hook_attach_impl PROPERTIES LINKER_LANGUAGE C)
target_include_directories(bpftime_inline_hook_attach_impl PUBLIC . ../../runtime/include)

if(BPFTIME_ENABLE_UNIT_TESTING AND NOT CMAKE_CROSSCOMPILING)
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
    "RUSTFLAGS=-Ccodegen-units=1 -Clink-arg=${engine}"
    ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_inline_hook
    --features native-tests --lib --target-dir ${dir}/tests)
  add_custom_target(bpftime_inline_hook_tests ALL COMMAND ${cmd} --no-run
    DEPENDS bpftime_inline_hook_attach_impl VERBATIM)
  add_test(NAME bpftime_inline_hook_tests COMMAND ${cmd} -- --test-threads=1)
endif()
