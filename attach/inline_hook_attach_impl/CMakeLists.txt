if(BPFTIME_ENABLE_UNIT_TESTING AND NOT CMAKE_CROSSCOMPILING)
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
    "RUSTFLAGS=-Ccodegen-units=1"
    ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_inline_hook
    --features native-tests --lib --target-dir ${CMAKE_CURRENT_BINARY_DIR}/tests)
  add_custom_target(bpftime_inline_hook_tests ALL COMMAND ${cmd} --no-run
    VERBATIM)
  add_test(NAME bpftime_inline_hook_tests COMMAND ${cmd} -- --test-threads=1)
endif()
