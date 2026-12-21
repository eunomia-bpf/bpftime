get_directory_property(triple DIRECTORY ../../runtime DEFINITION RUST_RS_TARGET_TRIPLE)
get_directory_property(target_args DIRECTORY ../../runtime DEFINITION RUST_RS_TARGET_FLAG)
set(dir "${CMAKE_CURRENT_BINARY_DIR}/rust")
set(host_env ${CMAKE_COMMAND} -E env BPFTIME_LLVM_JIT=$<BOOL:${BPFTIME_LLVM_JIT}>)
if(triple)
  string(TOUPPER "${triple}" target)
  string(REPLACE "-" "_" target "${target}")
  list(APPEND host_env "CARGO_TARGET_${target}_LINKER=${CMAKE_C_COMPILER}")
endif()
set(build_args --release --locked --offline ${target_args} --target-dir ${dir})
add_custom_target(bpftime-remote-host ALL
  COMMAND ${host_env} ${CARGO_EXECUTABLE} build ${build_args}
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
          ${dir}/${triple}/release/bpftime-remote-host ${CMAKE_CURRENT_BINARY_DIR}/
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  VERBATIM)
if(BPFTIME_ENABLE_UNIT_TESTING AND NOT CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BPFTIME_ENABLE_FRIDA)
    list(APPEND host_env BPFTIME_PRELOAD=$<TARGET_FILE:bpftime-agent>)
  endif()
  add_test(NAME bpftime_remote_host_e2e
    COMMAND ${host_env} ${CARGO_EXECUTABLE} test ${build_args}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
