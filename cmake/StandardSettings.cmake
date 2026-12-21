option(BPFTIME_ENABLE_INLINE_HOOK "Build the Linux inline_hook uprobe backend" OFF)
set(trap_default OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv")
    set(trap_default ON)
endif()
option(BPFTIME_ENABLE_TRAP_UPROBE "Build the trap (breakpoint + SIGTRAP) uprobe backend" ${trap_default})
set(frida_default ON)
if(BPFTIME_ENABLE_INLINE_HOOK OR BPFTIME_ENABLE_TRAP_UPROBE OR CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv")
    set(frida_default OFF)
endif()
option(BPFTIME_ENABLE_FRIDA "Build the frida-gum based uprobe backend" ${frida_default})

if(BPFTIME_ENABLE_INLINE_HOOK AND (BPFTIME_ENABLE_FRIDA OR BPFTIME_ENABLE_TRAP_UPROBE))
    message(FATAL_ERROR "BPFTIME_ENABLE_INLINE_HOOK requires BPFTIME_ENABLE_FRIDA=OFF and BPFTIME_ENABLE_TRAP_UPROBE=OFF")
endif()
if(BPFTIME_ENABLE_INLINE_HOOK AND (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64)$"))
    message(FATAL_ERROR "BPFTIME_ENABLE_INLINE_HOOK requires Linux x86-64 or AArch64")
endif()
if(BPFTIME_ENABLE_FRIDA AND CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv")
    message(FATAL_ERROR "BPFTIME_ENABLE_FRIDA is unavailable on RISC-V. Use BPFTIME_ENABLE_TRAP_UPROBE instead.")
endif()
if(BPFTIME_ENABLE_TRAP_UPROBE AND (NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR
   NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64|aarch64|arm64|riscv64)$"))
    message(FATAL_ERROR "BPFTIME_ENABLE_TRAP_UPROBE requires Linux x86-64, AArch64 or RISC-V 64")
endif()

option(BPFTIME_CUDA_ROOT "Root for CUDA installation" "")
option(BPFTIME_ENABLE_CUDA_ATTACH "Whether to enable CUDA attach" OFF)
set(BPFTIME_ROCM_ROOT "" CACHE PATH "Root for ROCm installation")
option(BPFTIME_ENABLE_ROCM_ATTACH "Whether to enable ROCM attach" OFF)
option(BPFTIME_BUILD_LUTHIER_EXAMPLES "Build the ROCm Luthier verification executable" OFF)

option(BPFTIME_UBPF_JIT "Use uBPF as jit backend." ON)
set(llvm_default OFF)
if(BPFTIME_ENABLE_CUDA_ATTACH OR BPFTIME_ENABLE_ROCM_ATTACH)
    set(llvm_default ON)
endif()
option(BPFTIME_LLVM_JIT "Compile native objects in the syscall server" ${llvm_default})
if(BPFTIME_ENABLE_CUDA_ATTACH AND NOT BPFTIME_LLVM_JIT)
    message(FATAL_ERROR "BPFTIME_ENABLE_CUDA_ATTACH requires BPFTIME_LLVM_JIT=ON for llvmbpf_vm")
endif()

option(BPFTIME_WARNINGS_AS_ERRORS "Treat compiler warnings as errors." OFF)
option(BPFTIME_ENABLE_UNIT_TESTING "Enable unit tests for the projects (from the `test` subfolder)." OFF)

# Generate compile_commands.json for clang based tools
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Export all symbols when building a shared library
if(BUILD_SHARED_LIBS)
  set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS OFF)
  set(CMAKE_CXX_VISIBILITY_PRESET hidden)
  set(CMAKE_VISIBILITY_INLINES_HIDDEN 1)
endif()

option(BPFTIME_ENABLE_LTO "Enable Interprocedural Optimization, aka Link Time Optimization (LTO)." OFF)
if(BPFTIME_ENABLE_LTO)
  include(CheckIPOSupported)
  check_ipo_supported(RESULT result OUTPUT output)
  if(result)
    set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
  else()
    message(SEND_ERROR "IPO is not supported: ${output}.")
  endif()
endif()

find_program(CCACHE_FOUND ccache)
if(CCACHE_FOUND)
  set_property(GLOBAL PROPERTY RULE_LAUNCH_COMPILE ccache)
  set_property(GLOBAL PROPERTY RULE_LAUNCH_LINK ccache)
endif()

option(BPFTIME_ENABLE_ASAN "Enable Address Sanitize to detect memory error." OFF)
if(BPFTIME_ENABLE_ASAN)
    add_compile_options(-fsanitize=address,undefined)
    add_link_options(-fsanitize=address,undefined)
endif()

# libFuzzer targets under tools/fuzz/. Coverage instrumentation needs clang.
option(BPFTIME_ENABLE_FUZZING "Build the libFuzzer targets (requires clang)." OFF)
if(BPFTIME_ENABLE_FUZZING)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "BPFTIME_ENABLE_FUZZING requires clang (-fsanitize=fuzzer)")
    endif()
    add_compile_options(-fsanitize=fuzzer-no-link,address,undefined)
    add_link_options(-fsanitize=address,undefined)
endif()

# whether to enable eBPF verifier in userspace
option(ENABLE_EBPF_VERIFIER "Whether to enable ebpf verifier" OFF)


# whether to build single static library
option(BPFTIME_BUILD_STATIC_LIB "Whether to build a single static library for different archive files" OFF)

# whether to build bpftime with libbpf and other linux headers
option(BPFTIME_BUILD_WITH_LIBBPF "Whether to build with libbpf and other linux headers" ON)

# whether to enable probe read check
option(ENABLE_PROBE_READ_CHECK "Whether to enable probe read check" ON)
# whether to enable probe write check
option(ENABLE_PROBE_WRITE_CHECK "Whether to enable probe write check" ON)
