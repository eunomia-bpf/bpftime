if(NOT MSVC)
  add_executable(shm-handler-name-bench bench_shm_handler_name.cpp)
  add_dependencies(shm-handler-name-bench runtime)
  target_link_libraries(shm-handler-name-bench PRIVATE
    runtime
    spdlog::spdlog
    pthread)
  target_include_directories(shm-handler-name-bench PRIVATE
    ${CMAKE_SOURCE_DIR}/runtime/include
    ${CMAKE_SOURCE_DIR}/runtime/src)
  if(APPLE)
    target_include_directories(shm-handler-name-bench BEFORE PRIVATE
      ${CMAKE_SOURCE_DIR}/runtime/compat/darwin/include)
  endif()
  set_property(TARGET shm-handler-name-bench PROPERTY CXX_STANDARD 20)
endif()
