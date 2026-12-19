add_executable(bpftimetool
  main.cpp
  bpftime_shm_json.cpp
)
target_link_libraries(bpftimetool PRIVATE argparse -lpthread -lm -ldl runtime)
target_include_directories(bpftimetool PUBLIC
  ../../third_party/
  ../../runtime/include
)
if(BPFTIME_LLVM_JIT)
  # The factory registers from a constructor; no ordinary symbol reference
  # pulls its archive member into this executable.
  target_link_libraries(bpftimetool PRIVATE
    -Wl,--whole-archive bpftime_llvm_vm -Wl,--no-whole-archive)
endif()
if(${BPFTIME_ENABLE_CUDA_ATTACH})
  include(../../cmake/cuda.cmake)
  find_cuda()
  target_link_directories(bpftimetool PUBLIC ${CUDA_LIBRARY_PATH})
  target_include_directories(bpftimetool PUBLIC ${CUDA_INCLUDE_PATH})
  target_link_libraries(bpftimetool PRIVATE ${CUDA_LIBS} bpftime_nv_attach_impl)
endif()
if(${BPFTIME_BUILD_WITH_LIBBPF})
  set(LIBBPF_INCLUDE_DIRS ${CMAKE_CURRENT_BINARY_DIR}/../../runtime/object/libbpf)
  target_include_directories(bpftimetool PUBLIC
    ${LIBBPF_INCLUDE_DIRS}/uapi
    ${LIBBPF_INCLUDE_DIRS}
  )
  target_link_libraries(bpftimetool PRIVATE bpftime-object)
endif()
if(${ENABLE_EBPF_VERIFIER})
  target_compile_definitions(bpftimetool PRIVATE ENABLE_BPFTIME_VERIFIER)
  target_link_libraries(bpftimetool PRIVATE bpftime-verifier)
endif()

install(TARGETS bpftimetool CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ~/.bpftime)
