include(rust.cmake)
attach_archive(simple bpftime_simple_check)
set(SIMPLE_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/include CACHE INTERNAL "Backend headers")
