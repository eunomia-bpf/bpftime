set(archive ${CMAKE_CURRENT_BINARY_DIR}/rust-target/${tools_triple}/release/libbpftime_aot.a)
add_custom_command(OUTPUT ${archive}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
            ${CARGO_EXECUTABLE} build --release --locked --offline ${tools_target}
            --target-dir ${CMAKE_CURRENT_BINARY_DIR}/rust-target
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS Cargo.toml Cargo.lock src/lib.rs src/native.rs ../object/Cargo.toml ../object/src/lib.rs
    VERBATIM)
set_source_files_properties(${archive} PROPERTIES EXTERNAL_OBJECT TRUE)
add_executable(bpftime-aot-cli ${archive})
set_target_properties(bpftime-aot-cli PROPERTIES OUTPUT_NAME bpftime-aot LINKER_LANGUAGE CXX)
add_dependencies(bpftime-aot-cli libbpf)
target_link_libraries(bpftime-aot-cli PRIVATE runtime ${LIBBPF_LIBRARIES} elf z)
if(BPFTIME_ENABLE_CUDA_ATTACH)
    include(../../cmake/cuda.cmake)
    find_cuda()
    target_link_directories(bpftime-aot-cli PRIVATE ${CUDA_LIBRARY_PATH})
    target_link_libraries(bpftime-aot-cli PRIVATE ${CUDA_LIBS} bpftime_nv_attach_impl)
endif()

install(TARGETS bpftime-aot-cli CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ~/.bpftime)
