set(dir ${CMAKE_CURRENT_BINARY_DIR})
set(archive ${dir}/${rust_triple}/release/libbpftime_verifier.a)
set(cargo_cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
    CXX=${CMAKE_CXX_COMPILER} CARGO_TARGET_DIR=${dir} CARGO_PROFILE_DEV_PANIC=unwind cargo)
file(GLOB_RECURSE sources CONFIGURE_DEPENDS src/*.rs native/* ebpf-verifier/src/* ebpf-verifier/external/*.cpp ebpf-verifier/external/*.h)
set(obj ${dir}/verifier.o)
add_custom_command(OUTPUT ${obj}
    COMMAND ${cargo_cmd} build --locked --offline --release ${rust_target}
    # Keep the standard library private when linking into another Rust archive.
    COMMAND ${CMAKE_LINKER} -r -u bpftime_verify_program -u bpftime_snapshot_maps
            -u bpftime_finish_maps -o ${obj} ${archive}
    COMMAND ${CMAKE_OBJCOPY} -R .llvmbc -R .llvmcmd
            --keep-global-symbol=bpftime_verify_program
            --keep-global-symbol=bpftime_snapshot_maps --keep-global-symbol=bpftime_finish_maps ${obj}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    BYPRODUCTS ${dir}/${rust_triple}/release/libbpftime_verifier.rlib
    DEPENDS Cargo.toml Cargo.lock build.rs ${sources}
    VERBATIM)
add_library(bpftime-verifier STATIC ${obj})
set_property(TARGET bpftime-verifier PROPERTY LINKER_LANGUAGE CXX)
target_link_libraries(bpftime-verifier PUBLIC ${CMAKE_DL_LIBS} pthread m)

if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT CMAKE_CROSSCOMPILING)
  # Expose the importer's dependencies beside it with the same panic strategy as the test.
  set(json_test ${dir}/json_test)
  add_custom_target(bpftime_verifier_tests
    COMMAND ${cargo_cmd} build ${cargo_options} -p bpftime_runtime -p bpftime_vm --features std
    COMMAND ${cargo_cmd} rustc ${cargo_options} -p bpftimetool --crate-type rlib
            --no-default-features --features verifier
    COMMAND rustc --edition=2021 --test tests/json_test.rs --cfg runtime
            --extern bpftime_runtime_rs=${dir}/debug/libbpftime_runtime_rs.rlib
            --extern bpftimetool=${dir}/debug/libbpftimetool.rlib
            --extern bpftime_verifier=${dir}/release/libbpftime_verifier.rlib
            -Ldependency=${dir}/debug
            -C link-arg=-Wl,--wrap=bpftime_snapshot_maps,--wrap=bpftime_finish_maps
            -o ${json_test}
    DEPENDS bpftime-verifier
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} VERBATIM)
  add_test(NAME bpftime_verifier_tests COMMAND ${cargo_cmd} test --locked --offline --release
           WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  add_test(NAME bpftime_json_verifier_tests COMMAND ${json_test})
endif()
