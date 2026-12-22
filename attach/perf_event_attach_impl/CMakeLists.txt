if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  attach_runtime_test(bpftime_perf_event_tests bpftime_perf_event software)
endif()
