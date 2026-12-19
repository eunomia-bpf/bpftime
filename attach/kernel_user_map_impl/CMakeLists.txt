# Kernel-user shared maps: the only bpftime component that links libbpf.
# It registers the four map implementations and the libbpf-backed support
# hooks through one explicit entry point, so the core runtime stays free of
# any libbpf dependency. Built only on Linux libbpf-enabled builds.
add_library(
  bpftime_kernel_user_map_impl STATIC
  kernel_user_map_ops.cpp
  array_map_kernel_user.cpp
  hash_map_kernel_user.cpp
  percpu_array_map_kernel_user.cpp
  perf_event_array_kernel_user.cpp
)

add_dependencies(bpftime_kernel_user_map_impl libbpf copy_headers)

set(KERNEL_USER_MAP_IMPL_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    CACHE STRING "Include path of kernel-user map impl")

target_include_directories(bpftime_kernel_user_map_impl
  PUBLIC
  ${KERNEL_USER_MAP_IMPL_INCLUDE}
  # Consumers (syscall server, agent, tests) include libbpf headers directly,
  # so expose the generated libbpf include tree as part of the link interface.
  ${LIBBPF_INCLUDE_DIRS}/uapi
  ${LIBBPF_INCLUDE_DIRS}
  PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}
  ${CMAKE_SOURCE_DIR}/runtime/src
  ${CMAKE_SOURCE_DIR}/vm/vm-core/include
  ${CMAKE_SOURCE_DIR}/vm/compat/include
  ${CMAKE_SOURCE_DIR}/runtime/include
  ${CMAKE_SOURCE_DIR}/third_party
  ${SPDLOG_INCLUDE}
  ${Boost_INCLUDE_DIRS}
)

# A static archive resolves no symbols itself; the consumers (agent, syscall
# server and the libbpf-enabled tests) already link runtime, so only the
# libbpf archives this component alone needs are propagated here.
target_link_libraries(bpftime_kernel_user_map_impl
  PUBLIC
  bpftime_vm
  ${LIBBPF_LIBRARIES}
  -lelf
  -lz
)

set_property(TARGET bpftime_kernel_user_map_impl PROPERTY CXX_STANDARD 20)

# Match the runtime's hot-path TLS model: these map objects run inside the
# LD_PRELOAD agent where a general-dynamic TLS access can re-enter malloc.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MSVC)
  target_compile_options(bpftime_kernel_user_map_impl PRIVATE -ftls-model=initial-exec)
endif()
