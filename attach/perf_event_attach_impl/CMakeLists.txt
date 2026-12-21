attach_archive(perf_event bpftime_perf_event_raw
  ../../runtime/src/ffi.rs ../../runtime/src/handler/table.rs ../../runtime/src/shm/async_ring.rs)
set(PERF_EVENT_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE INTERNAL "Backend headers")

if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  attach_runtime_test(bpftime_perf_event_tests bpftime_perf_event software)
endif()
