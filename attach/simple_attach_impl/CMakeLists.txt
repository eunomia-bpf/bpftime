attach_archive(simple bpftime_simple_check)
target_include_directories(bpftime_simple_attach_impl PUBLIC include)
set(SIMPLE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE INTERNAL "Backend headers")
