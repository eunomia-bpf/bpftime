add_library(bpftime_base_attach_impl INTERFACE)

set(BASE_ATTACH_IMPL_INCLUDE
    ${CMAKE_CURRENT_SOURCE_DIR}
    CACHE STRING "Include path of base_attach_impl")
target_include_directories(bpftime_base_attach_impl
                           INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})
add_dependencies(bpftime_base_attach_impl spdlog::spdlog)
target_link_libraries(bpftime_base_attach_impl INTERFACE spdlog::spdlog)

add_library(bpftime_attach_ctx STATIC context/bpf_attach_ctx.cpp)
set_property(TARGET bpftime_attach_ctx PROPERTY CXX_STANDARD 20)

target_include_directories(bpftime_attach_ctx PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/context)
target_link_libraries(bpftime_attach_ctx PUBLIC bpftime_base_attach_impl bpftime_vm spdlog::spdlog)
if(BPFTIME_ENABLE_ROCM_ATTACH)
  target_include_directories(bpftime_attach_ctx PRIVATE
    ${ROCM_INCLUDE_PATH} ${CMAKE_SOURCE_DIR}/attach/rocm_attach_impl)
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT MSVC)
  target_compile_options(bpftime_attach_ctx PRIVATE -ftls-model=initial-exec)
endif()
