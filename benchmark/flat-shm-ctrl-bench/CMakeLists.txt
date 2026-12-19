if(NOT MSVC)
  add_executable(flat-shm-ctrl-bench bench_flat_shm_ctrl.cpp)
  add_dependencies(flat-shm-ctrl-bench runtime)
  target_link_libraries(flat-shm-ctrl-bench PRIVATE
    runtime
    spdlog::spdlog
    pthread)
  target_include_directories(flat-shm-ctrl-bench PRIVATE
    ${CMAKE_SOURCE_DIR}/runtime/include
    ${CMAKE_SOURCE_DIR}/runtime/src)
  if(APPLE)
    target_include_directories(flat-shm-ctrl-bench BEFORE PRIVATE
      ${CMAKE_SOURCE_DIR}/runtime/compat/darwin/include)
  endif()
  set_property(TARGET flat-shm-ctrl-bench PROPERTY CXX_STANDARD 20)
endif()
