# Frida/Capstone-free software perf_event sampling backend. The sampler is
# header-only; this archive only builds the raw syscall shim.
add_library(bpftime_perf_event_attach_impl STATIC src/raw_syscall.cpp)

set(PERF_EVENT_ATTACH_IMPL_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    CACHE STRING "Include path of perf event attach impl")

target_include_directories(bpftime_perf_event_attach_impl
    PUBLIC ${PERF_EVENT_ATTACH_IMPL_INCLUDE})

# runtime and base_attach_impl propagate their include trees and spdlog.
target_link_libraries(bpftime_perf_event_attach_impl
    PUBLIC runtime bpftime_base_attach_impl)
