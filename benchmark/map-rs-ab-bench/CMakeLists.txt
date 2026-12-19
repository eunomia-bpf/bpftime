# A/B map microbenchmark. Built from identical source against both the
# legacy C++ map implementations and the no_std Rust runtime crate so the map
# facade performance can be compared on the same machine and build options.
if(NOT MSVC)
  add_executable(map-rs-ab-bench bench_maps.cpp)
  add_dependencies(map-rs-ab-bench runtime)
  target_link_libraries(map-rs-ab-bench PRIVATE
    runtime
    spdlog::spdlog
    pthread)
  target_include_directories(map-rs-ab-bench PRIVATE
    ${CMAKE_SOURCE_DIR}/runtime/include
    ${CMAKE_SOURCE_DIR}/runtime/src)
  set_property(TARGET map-rs-ab-bench PROPERTY CXX_STANDARD 20)
endif()
