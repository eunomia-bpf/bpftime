if(NOT MSVC)
  add_executable(lpm-trie-bench bench_lpm_trie.cpp)
  add_dependencies(lpm-trie-bench runtime)
  target_link_libraries(lpm-trie-bench PRIVATE
    runtime
    spdlog::spdlog
    pthread)
  target_include_directories(lpm-trie-bench PRIVATE
    ${CMAKE_SOURCE_DIR}/runtime/include
    ${CMAKE_SOURCE_DIR}/runtime/src)
  if(APPLE)
    target_include_directories(lpm-trie-bench BEFORE PRIVATE
      ${CMAKE_SOURCE_DIR}/runtime/compat/darwin/include)
  endif()
  set_property(TARGET lpm-trie-bench PROPERTY CXX_STANDARD 20)
endif()
