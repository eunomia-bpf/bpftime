# Header-only SEC("iter/task") userspace emulation. Depends only on the
# runtime target's exported includes; no frida/capstone and no build option.
add_library(bpftime_bpf_iter_attach_impl INTERFACE)

set(BPF_ITER_ATTACH_IMPL_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    CACHE STRING "Include path of the bpf iter/task attach impl")

target_include_directories(bpftime_bpf_iter_attach_impl
                           INTERFACE ${BPF_ITER_ATTACH_IMPL_INCLUDE})
target_link_libraries(bpftime_bpf_iter_attach_impl INTERFACE runtime)
