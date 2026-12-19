if(${BPFTIME_BUILD_WITH_LIBBPF})
  add_executable(simple-benchmark-with-embed-ebpf-calling test_embed.c)

  add_dependencies(simple-benchmark-with-embed-ebpf-calling bpftime_vm libbpf)
  target_compile_definitions(simple-benchmark-with-embed-ebpf-calling
      PRIVATE
  )
  target_link_libraries(simple-benchmark-with-embed-ebpf-calling bpftime_vm ${LIBBPF_LIBRARIES} elf z dl)
  target_include_directories(simple-benchmark-with-embed-ebpf-calling
      PRIVATE
      ${LIBBPF_INCLUDE_DIRS})
endif()

if(BPFTIME_ENABLE_CUDA_ATTACH)
  add_executable(gpu_array_map_host_perf
    gpu/host/gpu_array_map_host_perf.cpp)
  add_dependencies(gpu_array_map_host_perf runtime)
  target_link_libraries(gpu_array_map_host_perf
    PRIVATE
    runtime
    spdlog::spdlog
  )
  set_target_properties(gpu_array_map_host_perf
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/benchmark/gpu/host
  )
  add_executable(gpu_per_thread_array_map_host_perf
    gpu/host/gpu_per_thread_array_map_host_perf.cpp)
  add_dependencies(gpu_per_thread_array_map_host_perf runtime)
  target_link_libraries(gpu_per_thread_array_map_host_perf
    PRIVATE
    runtime
    spdlog::spdlog
  )
  set_target_properties(gpu_per_thread_array_map_host_perf
    PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/benchmark/gpu/host
  )
endif()

add_subdirectory(trap-uprobe)
add_subdirectory(stackid-bench)
add_subdirectory(lpm-trie-bench)
add_subdirectory(shm-handler-name-bench)
add_subdirectory(flat-shm-ctrl-bench)
add_subdirectory(map-rs-ab-bench)
