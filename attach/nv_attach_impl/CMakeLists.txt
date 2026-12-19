include(../../cmake/cuda.cmake)

# PTX transform passes now live under pass/
add_subdirectory(pass/ptxpass_core)
add_subdirectory(pass/ptxpass_kprobe_entry)
add_subdirectory(pass/ptxpass_kretprobe)
add_subdirectory(pass/ptxpass_kprobe_memcapture)

list(APPEND PTX_PASS_EXECUTABLE $<TARGET_FILE:ptxpass_kprobe_entry>)
list(APPEND PTX_PASS_EXECUTABLE $<TARGET_FILE:ptxpass_kretprobe>)
list(APPEND PTX_PASS_EXECUTABLE $<TARGET_FILE:ptxpass_kprobe_memcapture>)

message("PTX_PASS_EXECUTABLE=${PTX_PASS_EXECUTABLE}")


# Independent PTX compiler
add_subdirectory(ptx_compiler)

list(APPEND PTX_COMPILER_SHARED_LIB $<TARGET_FILE:nv_attach_impl_ptx_compiler>)

message("PTX_COMPILER_SHARED_LIB=${PTX_COMPILER_SHARED_LIB}")

# Moved GPU translation units. Boost.Interprocess 1.74 inline
# interprocess_exception constructors contain try/catch that cannot compile
# under the target-wide -fno-exceptions, so these TUs keep -fexceptions.
set(NV_GPU_TUS
    bpf_attach_ctx_cuda.cpp
    gpu_map_ops.cpp
    bpf_map/nv_gpu_gdrcopy.cpp
    bpf_map/nv_gpu_array_map.cpp
    bpf_map/nv_gpu_ringbuf_map.cpp
    bpf_map/nv_gpu_shared_hash_map.cpp
    gpu_kernel_shared/array_map_kernel_gpu.cpp
)

add_library(
    bpftime_nv_attach_impl STATIC
    nv_attach_impl.cpp
    nv_attach_private_data.cpp
    nv_attach_impl_frida_setup.cpp
    nv_attach_impl_patcher.cpp
    nv_attach_utils.cpp
    nv_attach_fatbin_record.cpp
    nv_elf_introspect.cpp
    ${NV_GPU_TUS}
)
set_source_files_properties(${NV_GPU_TUS} PROPERTIES COMPILE_OPTIONS
	$<$<COMPILE_LANGUAGE:CXX>:-fexceptions>)

# The moved GPU TUs include runtime map headers that now include the
# build-generated bpftime_runtime_rs.h. attach/ is configured before runtime/,
# so the runtime target is not available to link: add the generated include
# directory and an explicit file dependency Ninja resolves to the cargo step.
set(BPFTIME_RUNTIME_RS_HEADER
    ${CMAKE_BINARY_DIR}/runtime/generated/bpftime_runtime_rs.h)
set_source_files_properties(${NV_GPU_TUS} PROPERTIES OBJECT_DEPENDS
			    ${BPFTIME_RUNTIME_RS_HEADER})
target_include_directories(bpftime_nv_attach_impl PRIVATE
	${CMAKE_BINARY_DIR}/runtime/generated)

add_dependencies(
    bpftime_nv_attach_impl
    bpftime_base_attach_impl
    spdlog::spdlog
    FridaGum
    llvmbpf_vm
    bpftime_vm_compat
    ptxpass_core
    ptxpass_kprobe_entry
    ptxpass_kretprobe
    ptxpass_kprobe_memcapture
    nv_attach_impl_ptx_compiler
)
set(NV_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR} )
find_cuda()

target_include_directories(bpftime_nv_attach_impl PRIVATE ${SPDLOG_INCLUDE} ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_SOURCE_DIR}/third_party PUBLIC ${CMAKE_SOURCE_DIR}/runtime/ ${CMAKE_SOURCE_DIR}/runtime/include ${CMAKE_SOURCE_DIR}/runtime/src ${CMAKE_SOURCE_DIR}/vm/vm-core/include ${BASE_ATTACH_IMPL_INCLUDE} ${NV_ATTACH_IMPL_INCLUDE} ${CUDA_INCLUDE_PATH} ${FRIDA_GUM_INSTALL_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime ${CMAKE_CURRENT_SOURCE_DIR}/../../vm/llvm-jit/include ${CMAKE_CURRENT_SOURCE_DIR}/pass/ptxpass_core/include)

target_link_directories(bpftime_nv_attach_impl PUBLIC ${CUDA_LIBRARY_PATH} )

target_link_libraries(bpftime_nv_attach_impl PUBLIC bpftime_base_attach_impl spdlog::spdlog ${CUDA_LIBS} PRIVATE  ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a PUBLIC llvmbpf_vm bpftime_vm_compat ptxpass_core)

# GPU map TUs include "linux/bpf.h" and <bpf/libbpf.h>; inside the runtime
# target those resolved through its public libbpf include dirs and library.
if(BPFTIME_BUILD_WITH_LIBBPF)
  target_include_directories(bpftime_nv_attach_impl PRIVATE ${LIBBPF_INCLUDE_DIRS}/uapi ${LIBBPF_INCLUDE_DIRS})
  target_link_libraries(bpftime_nv_attach_impl PRIVATE ${LIBBPF_LIBRARIES} -lelf -lz)
  add_dependencies(bpftime_nv_attach_impl libbpf copy_headers)
endif()

set_property(TARGET bpftime_nv_attach_impl PROPERTY CXX_STANDARD 20)

if(${ENABLE_EBPF_VERIFIER})
  target_link_libraries(bpftime_nv_attach_impl PRIVATE bpftime-verifier)
  target_compile_definitions(bpftime_nv_attach_impl PRIVATE ENABLE_BPFTIME_VERIFIER)
endif()

# nv_attach_impl includes internal llvmbpf headers that include LLVM headers
# (e.g. vm/llvm-jit/src/llvm_jit_context.hpp). Make sure LLVM include dirs are
# available to this target as well.
if(DEFINED LLVM_INCLUDE_DIRS)
  target_include_directories(bpftime_nv_attach_impl PRIVATE ${LLVM_INCLUDE_DIRS})
endif()
get_target_property(LLVMBPF_VM_INCLUDES llvmbpf_vm INCLUDE_DIRECTORIES)
if(LLVMBPF_VM_INCLUDES)
  target_include_directories(bpftime_nv_attach_impl PRIVATE ${LLVMBPF_VM_INCLUDES})
endif()

# Put vm/compat/include first: its ebpf_inst.h shim has no BPF_REG_* enum,
# avoiding the clash with libbpf's uapi linux/bpf.h.
target_include_directories(bpftime_nv_attach_impl BEFORE PRIVATE ${CMAKE_SOURCE_DIR}/vm/compat/include)

# Create a build-time header file with the PTX pass paths
# This avoids shell escaping issues with colons and quotes
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/ptx_pass_config.h"
     CONTENT "#pragma once\nstatic constexpr const char *DEFAULT_PTX_PASS_EXECUTABLE = \"$<JOIN:${PTX_PASS_EXECUTABLE},:>\";static constexpr const char* DEFAULT_PTX_COMPILER_SHARED_LIB=\"$<JOIN:${PTX_COMPILER_SHARED_LIB},:>\";\n")


# SHELL: keeps the three flags together. Given as separate options, CMake
# de-duplicates the bare --whole-archive/--no-whole-archive against the ones
# other targets (bpftime_ubpf_vm) already put on the consumer's link line, the
# archive lands outside the window, and the strong GPU hook definitions that
# override the runtime's weak symbols (bpf_attach_ctx_cuda.cpp, gpu_map_ops.cpp)
# are dropped.
target_link_options(bpftime_nv_attach_impl PUBLIC "SHELL:-Wl,--whole-archive $<TARGET_FILE:bpftime_nv_attach_impl> -Wl,--no-whole-archive")

add_subdirectory(test)


find_package(OpenSSL REQUIRED)

target_link_libraries(bpftime_nv_attach_impl PRIVATE OpenSSL::SSL OpenSSL::Crypto)
target_include_directories(bpftime_nv_attach_impl PRIVATE ${OPENSSL_INCLUDE_DIR})
