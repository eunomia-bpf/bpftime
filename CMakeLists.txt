cmake_minimum_required(VERSION 3.15)

if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.24.0")
  cmake_policy(SET CMP0135 NEW)
endif()

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS} -fno-omit-frame-pointer")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fno-omit-frame-pointer")
set(CMAKE_LINKER_FLAGS "${CMAKE_LINKER_FLAGS} -fno-omit-frame-pointer")
add_definitions(-DLLVM_DISABLE_ABI_BREAKING_CHECKS_ENFORCING=1)

# set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -stdlib=libc++")
# set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -stdlib=libc++ -lc++abi")
# set(CMAKE_SHARED_LINKER_FLAGS "${CMAKE_SHARED_LINKER_FLAGS} -stdlib=libc++ -lc++abi")
#
# Project details
#
project(
  "bpftime"
  VERSION 0.9.0
  LANGUAGES C CXX
)

#
# Set project options
#
include(cmake/CompilerWarnings.cmake)
# Backends that select a compiler must do so before VM discovery.
file(GLOB backend_options CONFIGURE_DEPENDS "attach/*_attach_impl/options.cmake")
foreach(options IN LISTS backend_options)
  include("${options}")
endforeach()
include(cmake/StandardSettings.cmake)
include(cmake/Rust.cmake)

if(BPFTIME_ENABLE_UNIT_TESTING OR
   (BPFTIME_ENABLE_TRAP_UPROBE AND
    (NOT DEFINED BPFTIME_TRAP_ATTACH_BUILD_TESTS OR BPFTIME_TRAP_ATTACH_BUILD_TESTS)))
  enable_testing()
endif()

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE "Debug")
endif()

function(bpftime_archive target path)
  list(APPEND BPFTIME_STATIC_LIB_AR_CMDS
    COMMAND ${CMAKE_COMMAND} -E make_directory objs/${target}
    COMMAND bash ${CMAKE_SOURCE_DIR}/cmake/extract_and_rename.sh ${path} ${CMAKE_BINARY_DIR}/objs/${target})
  set(BPFTIME_STATIC_LIB_AR_CMDS ${BPFTIME_STATIC_LIB_AR_CMDS} PARENT_SCOPE)
  set(BPFTIME_STATIC_LIB_DEPS ${BPFTIME_STATIC_LIB_DEPS} ${target} PARENT_SCOPE)
endfunction()

if(${CMAKE_BUILD_TYPE} STREQUAL "Debug")
  message(STATUS "Enabling ubsan for Debug builds; Processor=${CMAKE_SYSTEM_PROCESSOR}")
  set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS}")

  if(${CMAKE_SYSTEM_PROCESSOR} MATCHES "arm((32.*)|(v6.*)|(v7.*))")
    message(STATUS "Linking libatomic on arm32 machines..")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -latomic")
  endif()
endif()

message(STATUS "Started CMake for ${PROJECT_NAME} v${PROJECT_VERSION}...\n")

# if option to build without libbpf is set
if(${BPFTIME_BUILD_WITH_LIBBPF})
  add_definitions(-DBPFTIME_BUILD_WITH_LIBBPF=1)
endif()

if(UNIX)
  add_compile_options("$<$<CONFIG:DEBUG>:-D_DEBUG>") # this will allow to use same _DEBUG macro available in both Linux as well as Windows - MSCV environment. Easy to put Debug specific code.
endif(UNIX)

set(CMAKE_C_STANDARD 99)
set(CMAKE_CXX_STANDARD 20)

#
# Setup alternative names
#
if(${PROJECT_NAME}_USE_ALT_NAMES)
  string(TOLOWER ${PROJECT_NAME} PROJECT_NAME_LOWERCASE)
  string(TOUPPER ${PROJECT_NAME} PROJECT_NAME_UPPERCASE)
else()
  set(PROJECT_NAME_LOWERCASE ${PROJECT_NAME})
  set(PROJECT_NAME_UPPERCASE ${PROJECT_NAME})
endif()

#
# Prevent building in the source directory
#
if(PROJECT_SOURCE_DIR STREQUAL PROJECT_BINARY_DIR)
  message(FATAL_ERROR "In-source builds not allowed. Please make a new directory (called a build directory) and run CMake from there.\n")
endif()

if(${BPFTIME_BUILD_WITH_LIBBPF})
  include(cmake/libbpf.cmake)
endif()

# install frida (not available on riscv64)
if(BPFTIME_ENABLE_FRIDA)
  include(cmake/frida.cmake)
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE YES)

if(BPFTIME_ENABLE_VERIFIER)
  set(ENABLE_EBPF_VERIFIER ON)
endif()
if(${ENABLE_EBPF_VERIFIER})
  # ebpf-verifier fetches its own Catch2 (v3.0.1), which then serves every
  # test target; use the pinned submodule instead so all tests build.
  set(FETCHCONTENT_SOURCE_DIR_CATCH2 "${CMAKE_CURRENT_SOURCE_DIR}/third_party/Catch2"
    CACHE PATH "Catch2 source used by FetchContent")
  add_subdirectory(bpftime-verifier)
else()
  message(STATUS "Skipping ebpf verifier")

  # Catch2
  message(STATUS "Adding Catch2 by subdirectory")
  add_subdirectory(third_party/Catch2)
endif()

# spdlog: compile without C++ exceptions (exports SPDLOG_NO_EXCEPTIONS and FMT_EXCEPTIONS=0)
set(SPDLOG_NO_EXCEPTIONS ON CACHE BOOL "Compile spdlog without C++ exceptions" FORCE)
set(SPDLOG_NO_THREAD_ID ON)
add_subdirectory(third_party/spdlog)

if(NOT DEFINED SPDLOG_ACTIVE_LEVEL)
  # spdlog evaluates SPDLOG_ACTIVE_LEVEL at compile time: log calls at or
  # below this level are compiled out entirely. Debug builds keep TRACE for
  # development, while optimized builds drop DEBUG/TRACE from hot paths (BPF
  # program execution, syscall/attach callbacks), where formatting the log
  # arguments would otherwise run on every event even when logging is off.
  set(SPDLOG_ACTIVE_LEVEL
      "$<IF:$<CONFIG:Debug>,SPDLOG_LEVEL_TRACE,SPDLOG_LEVEL_INFO>")
  message(STATUS "Setting SPDLOG_ACTIVE_LEVEL to ${SPDLOG_ACTIVE_LEVEL}")
endif()
add_compile_definitions(SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL})
message(STATUS "SPDLOG_ACTIVE_LEVEL=${SPDLOG_ACTIVE_LEVEL} (override with -DSPDLOG_ACTIVE_LEVEL=...)")

set(SPDLOG_INCLUDE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/spdlog/include)

if(BPFTIME_ENABLE_CUDA_ATTACH)
  add_compile_definitions(BPFTIME_ENABLE_CUDA_ATTACH=1)
endif()

if(BPFTIME_ENABLE_GDRCOPY)
  add_compile_definitions(BPFTIME_ENABLE_GDRCOPY=1)
  message(STATUS "Building with optional GDRCopy support (BPFTIME_ENABLE_GDRCOPY=1)")
endif()

# main library
add_subdirectory(vm)

add_subdirectory(attach)

add_subdirectory(runtime)

# The GPU map and CUDA attach sources live under attach/nv_attach_impl.
# Linking that backend pulls in its CUDA includes/libraries transitively and,
# via whole-archive, its strong GPU hook definitions override the runtime's
# weak fallback symbols.
if(${BPFTIME_ENABLE_CUDA_ATTACH})
  target_link_libraries(runtime INTERFACE bpftime_nv_attach_impl)
  target_compile_definitions(runtime INTERFACE BPFTIME_ENABLE_CUDA_ATTACH=1)
  add_dependencies(runtime bpftime_vm_compat llvmbpf_vm bpftime_nv_attach_impl)
  target_link_libraries(runtime INTERFACE bpftime_vm_compat llvmbpf_vm)
  target_include_directories(runtime INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/vm/llvm-jit/include)
endif()

foreach(backend IN LISTS optional_backends)
  add_subdirectory("${backend}")
endforeach()

# The syscall server is a top-level component: it links the `runtime`
# target but stays outside runtime/ so the injected agent core remains
# self-contained and the fake kernel can be reasoned about independently.
add_subdirectory(syscall-server)

# The injected agent is a top-level component, symmetric with syscall-server/.
add_subdirectory(agent)

option(BPFTIME_BUILD_RUNTIME_LIBRARY_EXAMPLE "Build the direct runtime-library example" OFF)
if(BPFTIME_BUILD_RUNTIME_LIBRARY_EXAMPLE)
  add_subdirectory(example/runtime_library)
endif()

option(BPFTIME_BUILD_MACOS_EXAMPLE "Build the macOS userspace uprobe + eBPF map example" OFF)
if(BPFTIME_BUILD_MACOS_EXAMPLE)
  add_subdirectory(example/macos)
endif()

# option to use probe read/write checks
if(ENABLE_PROBE_READ_CHECK)
  target_compile_definitions(runtime INTERFACE ENABLE_PROBE_READ_CHECK=1)
endif()

if(ENABLE_PROBE_WRITE_CHECK)
  target_compile_definitions(runtime INTERFACE ENABLE_PROBE_WRITE_CHECK=1)
endif()

add_subdirectory(tools)

# add to single archive if option is enabled
if(${BPFTIME_BUILD_STATIC_LIB})
  if(BPFTIME_UBPF_JIT)
    bpftime_archive(bpftime_ubpf_vm $<TARGET_FILE:bpftime_ubpf_vm>)
  endif()
  if(BPFTIME_ENABLE_FRIDA)
    bpftime_archive(FridaGum ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a)
  endif()
  if(BPFTIME_BUILD_WITH_LIBBPF)
    bpftime_archive(libbpf ${LIBBPF_LIBRARIES})
  endif()
  if(APPLE)
    bpftime_archive(bpftime_shm_json $<TARGET_FILE:bpftime_shm_json>)
  else()
    # The JSON archive already owns the runtime, VM and selected backends.
    list(APPEND BPFTIME_STATIC_LIB_AR_CMDS
      COMMAND ${CMAKE_COMMAND} -E make_directory objs/runtime
      COMMAND ${CMAKE_LINKER} -r -u bpftime_export_global_shm_to_json
        -o objs/runtime/shm_json.o $<TARGET_FILE:bpftime_shm_json>)
    list(APPEND BPFTIME_STATIC_LIB_DEPS bpftime_shm_json $<TARGET_FILE:bpftime_shm_json>)
  endif()
  bpftime_archive(spdlog $<TARGET_FILE:spdlog>)
  add_custom_command(OUTPUT "libbpftime.a"
    ${BPFTIME_STATIC_LIB_AR_CMDS}
    COMMAND ${CMAKE_COMMAND} -E remove libbpftime.a
    COMMAND ${CMAKE_AR} -qcs libbpftime.a objs/*/*.o
    COMMAND ${CMAKE_COMMAND} -E remove_directory objs
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    DEPENDS ${BPFTIME_STATIC_LIB_DEPS}
  )
  add_custom_target(bpftime_static_target ALL DEPENDS "libbpftime.a")
  add_library(bpftime_static STATIC IMPORTED GLOBAL)
  add_dependencies(bpftime_static bpftime_static_target)

  set_target_properties(bpftime_static
    PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_BINARY_DIR}/libbpftime.a"
  )

  install(FILES ${CMAKE_CURRENT_BINARY_DIR}/libbpftime.a
    DESTINATION ~/.bpftime
  )
endif()

if(${BUILD_ATTACH_IMPL_EXAMPLE})
  add_subdirectory(example/attach_implementation)
endif()

# benchmarks — libbpf-dependent ones are gated inside benchmark/CMakeLists.txt
add_subdirectory(benchmark)

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

set(DEST_DIR "$ENV{HOME}/.bpftime")
if(TARGET bpftime-syscall-backends)
  install(TARGETS bpftime-syscall-backends LIBRARY DESTINATION ${DEST_DIR})
endif()

if(${BPFTIME_BUILD_WITH_LIBBPF} AND BPFTIME_ENABLE_FRIDA)
  install(TARGETS bpftime-agent bpftime_text_segment_transformer bpftime-syscall-server CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ${DEST_DIR})
elseif(TARGET bpftime-agent)
  install(TARGETS bpftime-agent bpftime-syscall-server CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ${DEST_DIR})
endif()

# add_subdirectory(./example/mix-schedule-mnist/cpu)
