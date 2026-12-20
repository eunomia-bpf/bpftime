# Kernel-user shared maps: the only bpftime component that links libbpf. It
# defines the strong entry points overriding the runtime's weak fallbacks, so
# the core runtime stays free of any libbpf dependency. Linux libbpf builds only.
add_library(
  bpftime_kernel_user_map_impl STATIC
  kernel_user_map.c
  perf_event_array_kernel_user.c
)
# copy_headers materialises the libbpf uapi headers into ${LIBBPF_INCLUDE_DIRS}
# ("linux/perf_event.h"); depending only on the libbpf download step lets a
# partially written header race the compile as "unterminated #ifndef".
add_dependencies(bpftime_kernel_user_map_impl libbpf copy_headers bpftime_runtime_rs)

target_include_directories(bpftime_kernel_user_map_impl
  PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${LIBBPF_INCLUDE_DIRS}/uapi
  ${LIBBPF_INCLUDE_DIRS}
  PRIVATE
  ${CMAKE_BINARY_DIR}/runtime/generated
  ${CMAKE_SOURCE_DIR}/runtime/include
  ${CMAKE_SOURCE_DIR}/third_party
)

# A static archive only resolves symbols it is asked for, but the runtime's weak
# fallbacks already satisfy every entry point. Whole-archive this library into
# each consumer so its strong definitions are always present and win the link.
target_link_libraries(bpftime_kernel_user_map_impl
  PUBLIC ${LIBBPF_LIBRARIES} -lelf -lz)
# Keep the delimiters together: consumers also whole-archive the VM, and
# CMake de-duplicates separate options, dropping this backend's delimiters.
target_link_options(bpftime_kernel_user_map_impl INTERFACE
  "SHELL:-Wl,--whole-archive $<TARGET_FILE:bpftime_kernel_user_map_impl> -Wl,--no-whole-archive")

set_target_properties(bpftime_kernel_user_map_impl PROPERTIES
  C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
