
# The producer emits frame transitions together with the native instructions.
# Apply the local integration patch in the existing submodule source tree.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    find_package(Git REQUIRED)
    set(_ubpf_source "${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/ubpf")
    set(_unwind_patch "${CMAKE_CURRENT_SOURCE_DIR}/ubpf-unwind.patch")
    execute_process(COMMAND ${GIT_EXECUTABLE} -C ${_ubpf_source}
        apply --reverse --check ${_unwind_patch} RESULT_VARIABLE _already_applied
        OUTPUT_QUIET ERROR_QUIET)
    if(NOT _already_applied EQUAL 0)
        execute_process(COMMAND ${GIT_EXECUTABLE} -C ${_ubpf_source}
            apply ${_unwind_patch} RESULT_VARIABLE _patch_result)
        if(NOT _patch_result EQUAL 0)
            message(FATAL_ERROR "Unable to apply the uBPF unwind producer patch")
        endif()
    endif()
endif()
add_library(bpftime_ubpf_vm_obj OBJECT ./compat_ubpf.cpp ./jit_elf.cpp)

# add_subdirectory(ubpf)
set(UBPF_BUILD_DIR ${CMAKE_CURRENT_BINARY_DIR}/ubpf)
include(ExternalProject)
# Always propagate the configured toolchain into the uBPF ExternalProject.
# Previously these were only passed under CMAKE_CROSSCOMPILING, so a native
# build with a non-default compiler (e.g. a conda prefix) silently let uBPF use
# the system cc and fail to link against the conda sysroot. Cross-compilation
# still appends the platform/system-name arguments below.
set(UBPF_CMAKE_ARGS
  -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
  -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
  -DCMAKE_BUILD_TYPE=${CMAKE_BUILD_TYPE}
  -DCMAKE_SYSROOT=${CMAKE_SYSROOT}
  # bpftime only consumes libubpf.a; uBPF's own conformance runner and
  # upstream test suites need extra nested submodules that a shallow,
  # non-recursive checkout does not provide.
  -DUBPF_SKIP_EXTERNAL=ON
  -DUBPF_ENABLE_TESTS=OFF
)
if(CMAKE_CROSSCOMPILING)
    list(APPEND UBPF_CMAKE_ARGS
        -DCMAKE_SYSTEM_NAME=${CMAKE_SYSTEM_NAME}
        -DCMAKE_SYSTEM_PROCESSOR=${CMAKE_SYSTEM_PROCESSOR}
    )
endif()
ExternalProject_Add(
    ubpf
    SOURCE_DIR  ${CMAKE_CURRENT_SOURCE_DIR}/../../../third_party/ubpf
    BINARY_DIR ${UBPF_BUILD_DIR}
    BUILD_BYPRODUCTS ${UBPF_BUILD_DIR}/lib/libubpf.a ${UBPF_BUILD_DIR}/vm/ubpf_config.h
    CMAKE_ARGS ${UBPF_CMAKE_ARGS}
    BUILD_ALWAYS TRUE
    INSTALL_COMMAND ""
)
add_dependencies(bpftime_ubpf_vm_obj ubpf spdlog::spdlog bpftime_vm_compat)
target_link_libraries(bpftime_ubpf_vm_obj PRIVATE spdlog::spdlog)

add_library(bpftime_ubpf_vm STATIC $<TARGET_OBJECTS:bpftime_ubpf_vm_obj>)
target_link_libraries(bpftime_ubpf_vm PUBLIC ${UBPF_BUILD_DIR}/lib/libubpf.a bpftime_vm_compat spdlog::spdlog)
ExternalProject_Get_Property(ubpf SOURCE_DIR)
target_include_directories(bpftime_ubpf_vm_obj PRIVATE ${SOURCE_DIR}/vm/inc ${UBPF_BUILD_DIR}/vm/ ${CMAKE_CURRENT_SOURCE_DIR} ${SPDLOG_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/../../vm-core/include ${CMAKE_CURRENT_SOURCE_DIR}/../include)
