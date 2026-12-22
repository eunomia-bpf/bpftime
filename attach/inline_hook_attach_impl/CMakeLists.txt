set(hook ${rust_root}/third_party/bpftime-inline-hook)
file(GLOB_RECURSE hook_sources CONFIGURE_DEPENDS ${hook}/core/src/* ${hook}/ffi/src/*)
attach_object(inline_hook bpftime_inline_hook_register . ${resolver_sources} ${ops_sources}
  ../common/callback.rs ${hook_sources} ${hook}/ffi/build.rs ${hook}/ffi/rust/Cargo.toml ${hook}/core/Cargo.toml)
add_custom_command(OUTPUT ${obj} APPEND
  COMMAND ${CMAKE_OBJCOPY} --wildcard --keep-global-symbol=bpftime_inline_hook_* ${obj})
add_library(bpftime_inline_hook_attach_impl STATIC ${obj})
set_target_properties(bpftime_inline_hook_attach_impl PROPERTIES LINKER_LANGUAGE C)
target_include_directories(bpftime_inline_hook_attach_impl PUBLIC . ../../runtime/include)

if(BPFTIME_ENABLE_UNIT_TESTING AND NOT CMAKE_CROSSCOMPILING)
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
    "RUSTFLAGS=-Ccodegen-units=1"
    ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_inline_hook
    --features native-tests --lib --target-dir ${CMAKE_CURRENT_BINARY_DIR}/tests)
  add_custom_target(bpftime_inline_hook_tests ALL COMMAND ${cmd} --no-run
    DEPENDS bpftime_inline_hook_attach_impl VERBATIM)
  add_test(NAME bpftime_inline_hook_tests COMMAND ${cmd} -- --test-threads=1)
endif()
