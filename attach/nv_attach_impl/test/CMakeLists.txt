set(TEST_SOURCES
    nv_attach_impl_tests.cpp
    test_ptxpass.cpp
    test_cuda_compile.cpp
)
add_executable(bpftime_nv_attach_tests ${TEST_SOURCES})

target_include_directories(bpftime_nv_attach_tests PUBLIC ${CMAKE_SOURCE_DIR}/third_party
    PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/..)

option(TEST_LCOV "option for lcov" OFF)

if(${TEST_LCOV})
    target_link_libraries(bpftime_nv_attach_tests PRIVATE gcov)
    target_compile_options(bpftime_nv_attach_tests PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
endif()
add_dependencies(bpftime_nv_attach_tests bpftime_nv_attach_impl
    ptxpass_core ptxpass_kprobe_entry ptxpass_kretprobe ptxpass_kprobe_memcapture spdlog::spdlog)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ptxpass_test_paths.hpp"
    CONTENT "#define BPFTIME_KPROBE_ENTRY_PASS \"$<TARGET_FILE:ptxpass_kprobe_entry>\"\n#define BPFTIME_KRETPROBE_PASS \"$<TARGET_FILE:ptxpass_kretprobe>\"\n#define BPFTIME_KPROBE_MEMCAPTURE_PASS \"$<TARGET_FILE:ptxpass_kprobe_memcapture>\"\n")
target_include_directories(bpftime_nv_attach_tests PRIVATE
    ${CMAKE_SOURCE_DIR}/vm/compat/include
    "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(bpftime_nv_attach_tests PRIVATE ${CMAKE_DL_LIBS}
    bpftime_nv_attach_impl ptxpass_core spdlog::spdlog cuda runtime)
target_include_directories(bpftime_nv_attach_tests PRIVATE ${CMAKE_SOURCE_DIR}/runtime/ ${CMAKE_SOURCE_DIR}/runtime/include ${CMAKE_SOURCE_DIR}/runtime/src ${NV_ATTACH_IMPL_INCLUDE} ${CMAKE_SOURCE_DIR}/attach/nv_attach_impl/pass/ptxpass_core/include ${SPDLOG_INCLUDE})

add_test(NAME bpftime_nv_attach_tests COMMAND bpftime_nv_attach_tests)

set_property(TARGET bpftime_nv_attach_tests PROPERTY CXX_STANDARD 20)
