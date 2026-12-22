attach_archive(perf_event bpftime_perf_event_raw ../common/src/sys.rs
  ../../runtime/src/ffi.rs ../../runtime/src/handler/table.rs ../../runtime/src/shm/async_ring.rs)

if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  attach_runtime_test(bpftime_perf_event_tests bpftime_perf_event software)
endif()
