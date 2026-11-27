#
# Project settings
#

#
# library options
#
option(BPFTIME_LLVM_JIT "Use LLVM as jit backend." ON)
option(BPFTIME_UBPF_JIT "Use uBPF as jit backend." ON)

#
# Compiler options
#

option(BPFTIME_WARNINGS_AS_ERRORS "Treat compiler warnings as errors." OFF)

#
#
# CUDA options
#

option(BPFTIME_CUDA_ROOT "Root for CUDA installation" "")
option(BPFTIME_ENABLE_CUDA_ATTACH "Whether to enable CUDA attach" OFF)


#
#
# ROCm options
#

set(BPFTIME_ROCM_ROOT "" CACHE PATH "Root for ROCm installation")
option(BPFTIME_ENABLE_ROCM_ATTACH "Whether to enable ROCM attach" OFF)
option(BPFTIME_BUILD_LUTHIER_EXAMPLES "Build the ROCm Luthier verification executable" OFF)


#
# Unit testing
#
# Currently supporting: GoogleTest, Catch2.

option(BPFTIME_ENABLE_UNIT_TESTING "Enable unit tests for the projects (from the `test` subfolder)." OFF)

#
# Miscelanious options
#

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

# libFuzzer targets under runtime/fuzz. Coverage instrumentation needs clang.
option(BPFTIME_ENABLE_FUZZING "Build the libFuzzer targets (requires clang)." OFF)
if(BPFTIME_ENABLE_FUZZING)
    if(NOT CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        message(FATAL_ERROR "BPFTIME_ENABLE_FUZZING requires clang (-fsanitize=fuzzer)")
    endif()
    add_compile_options(-fsanitize=fuzzer-no-link,address,undefined)
    add_link_options(-fsanitize=address,undefined)
endif()

if(CMAKE_SYSTEM_PROCESSOR MATCHES "^riscv")
    set(BPFTIME_ENABLE_TRAP_UPROBE ON CACHE BOOL "Build the trap (breakpoint + SIGTRAP) uprobe backend" FORCE)
    set(BPFTIME_ENABLE_FRIDA OFF CACHE BOOL "Build the frida-gum based uprobe backend" FORCE)
else()
    set(BPFTIME_ENABLE_TRAP_UPROBE OFF CACHE BOOL "Build the trap (breakpoint + SIGTRAP) uprobe backend" FORCE)
    option(BPFTIME_ENABLE_FRIDA "Build the frida-gum based uprobe backend" ON)
endif()

option(BPFTIME_ENABLE_MPK "Enable Memory Protection Keys for the share memory." OFF)
if(BPFTIME_ENABLE_MPK)
    add_definitions(-DBPFTIME_ENABLE_MPK)
endif()

option(BPFTIME_ENABLE_IOURING_EXT "Enable iouring helpers extensions." OFF)
if(BPFTIME_ENABLE_IOURING_EXT)
    add_definitions(-DBPFTIME_ENABLE_IOURING_EXT)
endif()

# whether to enable eBPF verifier in userspace
option(ENABLE_EBPF_VERIFIER "Whether to enable ebpf verifier" OFF)

# whether to build with bpftime daemon
option(BUILD_BPFTIME_DAEMON "Whether to build the bpftime daemon" ON)

# whether to build single static library
option(BPFTIME_BUILD_STATIC_LIB "Whether to build a single static library for different archive files" OFF)

# whether to build bpftime with libbpf and other linux headers
option(BPFTIME_BUILD_WITH_LIBBPF "Whether to build with libbpf and other linux headers" ON)

# whether to enable probe read check
option(ENABLE_PROBE_READ_CHECK "Whether to enable probe read check" ON)
# whether to enable probe write check
option(ENABLE_PROBE_WRITE_CHECK "Whether to enable probe write check" ON)

# The injected agent's optional per-process control socket. Compiled in by
# default but, on the Linux LD_PRELOAD path, still dormant until the runtime
# BPFTIME_ENABLE_AGENT_IPC opt-in is set (DECISIONS #951: a background thread
# exists only behind a compile-time flag).
option(BPFTIME_ENABLE_AGENT_IPC_SERVER "Build the agent's per-process AF_UNIX control socket worker" ON)
