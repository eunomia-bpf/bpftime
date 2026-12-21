include(../simple_attach_impl/rust.cmake)
attach_archive(perf_event bpftime_perf_event_raw
  ../../runtime/src/ffi.rs ../../runtime/src/handler/table.rs ../../runtime/src/shm/async_ring.rs)
set(PERF_EVENT_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE INTERNAL "Backend headers")
