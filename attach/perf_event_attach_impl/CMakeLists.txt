# Frida/Capstone-free software perf_event sampling backend. The sampler is
# header-only; this archive only builds the raw syscall shim.
add_library(bpftime_perf_event_attach_impl STATIC src/raw_syscall.cpp)
if(NOT MSVC)
  set_property(SOURCE src/raw_syscall.cpp APPEND PROPERTY COMPILE_OPTIONS -fno-exceptions)
  if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    set_property(SOURCE src/raw_syscall.cpp APPEND PROPERTY
        COMPILE_OPTIONS -Werror=exit-time-destructors)
  endif()
endif()

set(PERF_EVENT_ATTACH_IMPL_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    CACHE STRING "Include path of perf event attach impl")

target_include_directories(bpftime_perf_event_attach_impl
    PUBLIC ${PERF_EVENT_ATTACH_IMPL_INCLUDE})

# runtime and base_attach_impl propagate their include trees and spdlog;
# the sampler header drives bpf_attach_ctx, which now lives in base_attach_impl.
target_link_libraries(bpftime_perf_event_attach_impl
    PUBLIC runtime bpftime_base_attach_impl bpftime_attach_ctx)
