
add_library(bpftime-object OBJECT
    bpf_object.cpp
  )

add_dependencies(bpftime-object bpftime_runtime_rs)
target_include_directories(bpftime-object PUBLIC ${CMAKE_BINARY_DIR}/runtime/generated)

# bpf_object.cpp uses no frida-gum; frida stays an assembly-layer dependency
# and never enters this object library's link interface.
if(${BPFTIME_BUILD_WITH_LIBBPF})
  add_dependencies(bpftime-object copy_headers libbpf spdlog::spdlog bpftime_vm)
  target_link_libraries(bpftime-object
    PUBLIC
    ${LIBBPF_LIBRARIES}
    -lpthread
    -lm
    -ldl
    -lelf
    -lz
    spdlog::spdlog
    bpftime_vm
  )

  target_include_directories(bpftime-object PUBLIC
    ${LIBBPF_INCLUDE_DIRS}/uapi
    ${LIBBPF_INCLUDE_DIRS}
    $<INSTALL_INTERFACE:runtime>
    $<INSTALL_INTERFACE:runtime/src>
    $<INSTALL_INTERFACE:include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../vm/include>
    ${SPDLOG_INCLUDE}
    INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}
  )
else()
  add_dependencies(bpftime-object spdlog::spdlog bpftime_vm)
  target_link_libraries(bpftime-object
    PUBLIC
    -lpthread
    -lm
    -ldl
    -lelf
    -lz
    spdlog::spdlog
    bpftime_vm
  )

  target_include_directories(bpftime-object PUBLIC
    $<INSTALL_INTERFACE:runtime>
    $<INSTALL_INTERFACE:runtime/src>
    $<INSTALL_INTERFACE:include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../vm/include>
    ${SPDLOG_INCLUDE}
    INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}
  )
endif()
# Darwin builds resolve the epoll/perf compat types from the runtime shim.
if(APPLE)
  target_include_directories(bpftime-object PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/compat/darwin/include>)
endif()
set(BPFTIME_OBJECT_INCLUDE_DIRS ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)
