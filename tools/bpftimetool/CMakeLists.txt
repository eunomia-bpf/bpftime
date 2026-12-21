get_directory_property(triple DIRECTORY ${PROJECT_SOURCE_DIR}/runtime DEFINITION RUST_RS_TARGET_TRIPLE)
get_directory_property(target_flag DIRECTORY ${PROJECT_SOURCE_DIR}/runtime DEFINITION RUST_RS_TARGET_FLAG)
file(GLOB sources CONFIGURE_DEPENDS src/*.rs)
function(build_archive name)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  set(archive ${dir}/${triple}/release/libbpftimetool.a)
  add_custom_command(OUTPUT ${archive}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS ${CARGO_EXECUTABLE} build
      --release --locked --offline --no-default-features ${target_flag}
      --features "$<JOIN:${ARGN},,>" --target-dir ${dir}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS Cargo.toml Cargo.lock ${sources} build.rs ../../runtime/src/ffi.rs ../../runtime/src/handler/table.rs
    VERBATIM)
  add_custom_target(${name}_build DEPENDS ${archive})
  add_library(${name} STATIC IMPORTED GLOBAL)
  set_target_properties(${name} PROPERTIES IMPORTED_LOCATION ${archive})
  add_dependencies(${name} ${name}_build)
endfunction()

set(features $<$<BOOL:${BPFTIME_BUILD_WITH_LIBBPF}>:libbpf> $<$<BOOL:${ENABLE_EBPF_VERIFIER}>:verifier>)
build_archive(bpftime_tool_rs cli ${features} $<$<BOOL:${BPFTIME_ENABLE_CUDA_ATTACH}>:cuda> $<$<BOOL:${BPFTIME_ENABLE_ROCM_ATTACH}>:rocm>)
add_executable(bpftimetool ../cli/log_output.cpp)
target_link_libraries(bpftimetool PRIVATE bpftime_tool_rs syscall_rs runtime spdlog::spdlog)
if(BPFTIME_ENABLE_CUDA_ATTACH)
  target_link_libraries(bpftimetool PRIVATE bpftime_nv_attach_impl)
endif()
if(ENABLE_EBPF_VERIFIER)
  target_link_libraries(bpftimetool PRIVATE bpftime-verifier)
endif()
if(BPFTIME_BUILD_STATIC_LIB OR TARGET bpftime_json_verifier_tests)
  build_archive(bpftime_shm_json ${features})
endif()

install(TARGETS bpftimetool CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ~/.bpftime)

if(TARGET bpftime_json_verifier_tests)
  target_link_libraries(bpftime_json_verifier_tests PRIVATE bpftime_shm_json runtime bpftime-verifier)
endif()
