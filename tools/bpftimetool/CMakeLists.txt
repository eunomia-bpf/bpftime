file(GLOB sources CONFIGURE_DEPENDS src/*.rs)
function(build_archive name)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/${name})
  set(archive ${dir}/${rust_triple}/release/libbpftimetool.a)
  add_custom_command(OUTPUT ${archive}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
      BPFTIME_LLVM_JIT=$<BOOL:${BPFTIME_LLVM_JIT}> ${cargo_build} bpftimetool
      --no-default-features --features "$<JOIN:${ARGN},,>" --target-dir ${dir}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS Cargo.toml ${rust_workspace} ${sources} ${runtime_sources}
    VERBATIM)
  set(${name}_archive ${archive} PARENT_SCOPE)
endfunction()

set(features $<$<BOOL:${BPFTIME_BUILD_WITH_LIBBPF}>:libbpf> $<$<BOOL:${ENABLE_EBPF_VERIFIER}>:verifier>)
build_archive(bpftime_tool_rs cli ${features} $<$<BOOL:${BPFTIME_ENABLE_CUDA_ATTACH}>:cuda> $<$<BOOL:${BPFTIME_ENABLE_ROCM_ATTACH}>:rocm>)
set_source_files_properties(${bpftime_tool_rs_archive} PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(bpftimetool ${bpftime_tool_rs_archive})
set_property(TARGET bpftimetool PROPERTY LINKER_LANGUAGE CXX)
target_link_libraries(bpftimetool PRIVATE syscall_rs ${tool_libs})
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_dependencies(bpftimetool bpftime_perf_event_attach_impl)
  target_link_libraries(bpftimetool PRIVATE $<TARGET_FILE:bpftime_perf_event_attach_impl>)
endif()
if(ENABLE_EBPF_VERIFIER)
  target_link_libraries(bpftimetool PRIVATE bpftime-verifier)
endif()
if(BPFTIME_BUILD_STATIC_LIB OR TARGET bpftime_json_verifier_tests)
  build_archive(bpftime_shm_json ${features})
  add_custom_target(bpftime_shm_json_build DEPENDS ${bpftime_shm_json_archive})
  add_library(bpftime_shm_json STATIC IMPORTED GLOBAL)
  set_property(TARGET bpftime_shm_json PROPERTY IMPORTED_LOCATION ${bpftime_shm_json_archive})
  add_dependencies(bpftime_shm_json bpftime_shm_json_build)
endif()

install(TARGETS bpftimetool CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ~/.bpftime)

if(TARGET bpftime_json_verifier_tests)
  target_link_libraries(bpftime_json_verifier_tests PRIVATE bpftime_shm_json runtime bpftime-verifier)
endif()
