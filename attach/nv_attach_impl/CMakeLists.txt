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


# Keep Rust internals local when several static libraries include std.
# Drop embedded bitcode before archiving the native relocatable object.
attach_object(nv_attach_rs nv_symbols_new .)
add_custom_command(OUTPUT ${obj} APPEND COMMAND ${CMAKE_OBJCOPY}
    --remove-section=.llvmbc --remove-section=.llvmcmd
    --wildcard --keep-global-symbol=DW.ref.* --keep-global-symbol=nv_* ${obj})
add_library(nv_attach_impl_ptx_compiler SHARED ${obj})
set_target_properties(nv_attach_impl_ptx_compiler PROPERTIES LINKER_LANGUAGE CXX
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/ptx_compiler)
# Keep the compiler plugin independent from the runtime and CUDA driver.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/compiler.map" CONTENT
    "{ global: nv_attach_impl_*; local: *; };\n")
target_link_options(nv_attach_impl_ptx_compiler PRIVATE
    "LINKER:--gc-sections,--version-script=${CMAKE_CURRENT_BINARY_DIR}/compiler.map,-z,defs")

list(APPEND PTX_COMPILER_SHARED_LIB $<TARGET_FILE:nv_attach_impl_ptx_compiler>)

message("PTX_COMPILER_SHARED_LIB=${PTX_COMPILER_SHARED_LIB}")

# GPU map allocation can throw during setup.
set(NV_GPU_TUS
    bpf_attach_ctx_cuda.cpp
    gpu_map_ops.cpp
    gpu_kernel_shared/array_map_kernel_gpu.cpp
)

add_library(
    bpftime_nv_attach_impl STATIC
    ${obj}
    nv_attach_impl.cpp
    nv_attach_private_data.cpp
    nv_attach_impl_frida_setup.cpp
    nv_attach_impl_patcher.cpp
    nv_attach_utils.cpp
    nv_attach_fatbin_record.cpp
    ${NV_GPU_TUS}
)
set_source_files_properties(${NV_GPU_TUS} PROPERTIES COMPILE_OPTIONS
	$<$<COMPILE_LANGUAGE:CXX>:-fexceptions>)

# The base attach interface links runtime, which already depends on this
# backend. Only the generated C declarations are needed to compile it.
target_include_directories(bpftime_nv_attach_impl PRIVATE
    ${CMAKE_BINARY_DIR}/runtime/generated)
add_dependencies(
    bpftime_nv_attach_impl
    bpftime_runtime_rs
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
set(NV_ATTACH_IMPL_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/include)
find_cuda()
target_link_libraries(nv_attach_impl_ptx_compiler PRIVATE ${NVPTXCOMPILER_LIB})

target_include_directories(bpftime_nv_attach_impl PRIVATE ${SPDLOG_INCLUDE} ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_SOURCE_DIR}/third_party PUBLIC ${CMAKE_SOURCE_DIR}/runtime/ ${CMAKE_SOURCE_DIR}/runtime/include ${CMAKE_SOURCE_DIR}/runtime/src ${CMAKE_SOURCE_DIR}/vm/vm-core/include ${BASE_ATTACH_IMPL_INCLUDE} ${NV_ATTACH_IMPL_INCLUDE} ${CUDA_INCLUDE_PATH} ${FRIDA_GUM_INSTALL_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime ${CMAKE_CURRENT_SOURCE_DIR}/../../vm/llvm-jit/include ${CMAKE_CURRENT_SOURCE_DIR}/pass/ptxpass_core/include)

target_link_directories(bpftime_nv_attach_impl PUBLIC ${CUDA_LIBRARY_PATH} )

target_link_libraries(bpftime_nv_attach_impl PUBLIC spdlog::spdlog ${CUDA_LIBS} PRIVATE  ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a PUBLIC llvmbpf_vm bpftime_vm_compat ptxpass_core)

# GPU map TUs include "linux/bpf.h" and <bpf/libbpf.h>; inside the runtime
# target those resolved through its public libbpf include dirs and library.
if(BPFTIME_BUILD_WITH_LIBBPF)
  target_include_directories(bpftime_nv_attach_impl PRIVATE ${LIBBPF_INCLUDE_DIRS}/uapi ${LIBBPF_INCLUDE_DIRS})
  target_link_libraries(bpftime_nv_attach_impl PRIVATE ${LIBBPF_LIBRARIES} -lelf -lz)
  add_dependencies(bpftime_nv_attach_impl libbpf copy_headers)
endif()

set_property(TARGET bpftime_nv_attach_impl PROPERTY CXX_STANDARD 20)
target_compile_definitions(bpftime_nv_attach_impl PRIVATE BPFTIME_ENABLE_CUDA_ATTACH=1)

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
# The preload target already links this archive whole.
target_link_options(bpftime_nv_attach_impl INTERFACE
  "$<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,bpftime-agent>>:SHELL:-Wl,--whole-archive $<TARGET_FILE:bpftime_nv_attach_impl> -Wl,--no-whole-archive>")

add_subdirectory(test)


find_package(OpenSSL REQUIRED)

target_link_libraries(bpftime_nv_attach_impl PRIVATE OpenSSL::SSL OpenSSL::Crypto)
target_include_directories(bpftime_nv_attach_impl PRIVATE ${OPENSSL_INCLUDE_DIR})
