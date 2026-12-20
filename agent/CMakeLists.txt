find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
set(AGENT_RS_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(AGENT_RS_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(AGENT_RS_HEADER ${AGENT_RS_GENERATED_DIR}/bpftime_agent_rs.h)
set(AGENT_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/rust-target)
if(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
  set(AGENT_RS_TARGET_TRIPLE aarch64-unknown-linux-gnu)
elseif(CMAKE_CROSSCOMPILING AND CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
  set(AGENT_RS_TARGET_TRIPLE riscv64gc-unknown-linux-gnu)
endif()
if(AGENT_RS_TARGET_TRIPLE)
  set(AGENT_RS_TARGET_FLAG --target ${AGENT_RS_TARGET_TRIPLE})
  set(AGENT_RS_ARCHIVE ${AGENT_RS_TARGET_DIR}/${AGENT_RS_TARGET_TRIPLE}/release/libbpftime_agent_rs.a)
else()
  set(AGENT_RS_ARCHIVE ${AGENT_RS_TARGET_DIR}/release/libbpftime_agent_rs.a)
endif()
add_custom_command(
  OUTPUT ${AGENT_RS_ARCHIVE} ${AGENT_RS_HEADER}
  COMMAND ${CMAKE_COMMAND} -E env BPFTIME_RS_HEADER_OUT=${AGENT_RS_HEADER}
          ${CARGO_EXECUTABLE} build --release --offline ${AGENT_RS_TARGET_FLAG}
          --manifest-path ${AGENT_RS_DIR}/Cargo.toml --target-dir ${AGENT_RS_TARGET_DIR}
  DEPENDS ${AGENT_RS_DIR}/Cargo.toml ${AGENT_RS_DIR}/build.rs
          ${AGENT_RS_DIR}/src/lib.rs ${AGENT_RS_DIR}/src/filter.rs
          ${AGENT_RS_DIR}/src/ipc.rs ${AGENT_RS_DIR}/src/ffi.rs
  COMMENT "Building panic-free no_std Rust agent core (offline)"
  VERBATIM USES_TERMINAL)
add_custom_target(bpftime_agent_rs DEPENDS ${AGENT_RS_ARCHIVE} ${AGENT_RS_HEADER})
set(AGENT_FILTER_RS_TARGET_DIR ${CMAKE_CURRENT_BINARY_DIR}/filter-rust-target)
if(AGENT_RS_TARGET_TRIPLE)
  set(AGENT_FILTER_RS_ARCHIVE ${AGENT_FILTER_RS_TARGET_DIR}/${AGENT_RS_TARGET_TRIPLE}/release/libbpftime_agent_rs.a)
else()
  set(AGENT_FILTER_RS_ARCHIVE ${AGENT_FILTER_RS_TARGET_DIR}/release/libbpftime_agent_rs.a)
endif()
add_custom_command(
  OUTPUT ${AGENT_FILTER_RS_ARCHIVE}
  COMMAND ${CARGO_EXECUTABLE} build --release --offline --features filter-only
          ${AGENT_RS_TARGET_FLAG} --manifest-path ${AGENT_RS_DIR}/Cargo.toml
          --target-dir ${AGENT_FILTER_RS_TARGET_DIR}
  DEPENDS ${AGENT_RS_DIR}/Cargo.toml
          ${AGENT_RS_DIR}/src/lib.rs ${AGENT_RS_DIR}/src/filter.rs
          ${AGENT_RS_DIR}/src/ipc.rs ${AGENT_RS_DIR}/src/ffi.rs
  COMMENT "Building Rust process-filter test core (offline)"
  VERBATIM USES_TERMINAL)
add_custom_target(bpftime_agent_filter_rs DEPENDS ${AGENT_FILTER_RS_ARCHIVE})

add_library(bpftime-agent SHARED
  agent.cpp
)
add_dependencies(bpftime-agent bpftime_agent_rs)
target_include_directories(bpftime-agent PRIVATE ${AGENT_RS_GENERATED_DIR})

set(AGENT_DEPS spdlog::spdlog)
if(BPFTIME_ENABLE_FRIDA)
  list(APPEND AGENT_DEPS FridaGum bpftime_frida_uprobe_attach_impl)
endif()
if(${BPFTIME_BUILD_WITH_LIBBPF})
  list(APPEND AGENT_DEPS bpftime_syscall_trace_attach_impl)
endif()
add_dependencies(bpftime-agent ${AGENT_DEPS})

set_target_properties(bpftime-agent PROPERTIES CXX_STANDARD 20 LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/agent.version)

if(UNIX AND NOT APPLE)
  target_link_options(bpftime-agent PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/agent.version)
endif()

if(${TEST_LCOV})
  target_compile_options(bpftime-agent PRIVATE -fprofile-arcs -ftest-coverage -fprofile-update=atomic)
  target_link_options(bpftime-agent PRIVATE -fprofile-arcs)
endif()

# Force link VM compat libraries so constructor-based factory registration is retained
if(${BPFTIME_UBPF_JIT})
  add_dependencies(bpftime-agent bpftime_ubpf_vm)
  if(APPLE)
    target_link_options(bpftime-agent PUBLIC "-Wl,-force_load,$<TARGET_FILE:bpftime_ubpf_vm>")
  else()
    target_link_options(bpftime-agent PUBLIC "-Wl,--whole-archive" "$<TARGET_FILE:bpftime_ubpf_vm>" "-Wl,--no-whole-archive")
  endif()
  target_link_libraries(bpftime-agent PUBLIC bpftime_ubpf_vm)
endif()

if(${BPFTIME_LLVM_JIT})
  add_dependencies(bpftime-agent bpftime_llvm_vm llvmbpf_vm)
  target_link_libraries(bpftime-agent PUBLIC bpftime_llvm_vm)
  # Statically embed the compat_llvm constructor TU to guarantee VM factory registration in LD_PRELOAD context
  target_sources(bpftime-agent PRIVATE $<TARGET_OBJECTS:bpftime_llvm_vm_obj>)
endif()

if(${BPFTIME_ENABLE_CUDA_ATTACH})
  add_dependencies(bpftime-agent bpftime_llvm_vm llvmbpf_vm bpftime_vm)
  target_link_options(bpftime-agent PUBLIC "-Wl,--whole-archive" "$<TARGET_FILE:bpftime_nv_attach_impl>" "$<TARGET_FILE:bpftime_llvm_vm>" "$<TARGET_FILE:bpftime_vm>" "$<TARGET_FILE:llvmbpf_vm>" "-Wl,--no-whole-archive")
  target_link_libraries(bpftime-agent PUBLIC bpftime_nv_attach_impl)
  target_include_directories(bpftime-agent PUBLIC ${NV_ATTACH_IMPL_INCLUDE})
  list(APPEND EXTRA_LINK_LIBS bpftime_llvm_vm
    bpftime_vm
    llvmbpf_vm)
endif()

if(${BPFTIME_ENABLE_ROCM_ATTACH})
  # The LLVM compat object is already embedded above. Whole-archiving it
  # again duplicates its definitions; ordinary dependencies retain the VM.
  target_link_libraries(bpftime-agent PUBLIC bpftime_rocm_attach_impl)
  target_include_directories(bpftime-agent PUBLIC ${ROCM_ATTACH_IMPL_INCLUDE})
  # Diagnose missing static Luthier/LLVM dependencies during the link, rather
  # than deferring them until the agent is loaded into an application.
  # Also hide linker-generated Luthier section boundaries from other DSOs.
  target_link_options(bpftime-agent PRIVATE -Wl,-z,defs
    -Wl,-z,start-stop-visibility=hidden)
endif()

# Include directories
target_include_directories(bpftime-agent
  PRIVATE
  ../runtime/include
  ../third_party/
  ${SPDLOG_INCLUDE}
)
if(BPFTIME_ENABLE_FRIDA)
  target_include_directories(bpftime-agent PRIVATE
    ${FRIDA_GUM_INSTALL_DIR}
    ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE}
  )
endif()
if(${BPFTIME_BUILD_WITH_LIBBPF})
  target_include_directories(bpftime-agent PRIVATE
    ${SYSCALL_TRACE_ATTACH_IMPL_INCLUDE}
    ${NV_ATTACH_IMPL_INCLUDE}
  )
endif()

# GNU defaults; Darwin folds pthread/dl into libSystem and uses -export_dynamic.
set(AGENT_PLATFORM_LIBS -lpthread -lm -ldl)
set(AGENT_EXPORT_DYNAMIC -Wl,-export-dynamic)
if(APPLE)
  set(AGENT_PLATFORM_LIBS -lm)
  set(AGENT_EXPORT_DYNAMIC -Wl,-export_dynamic)
endif()
target_link_libraries(bpftime-agent
  PUBLIC
  runtime
  ${AGENT_PLATFORM_LIBS}
  spdlog::spdlog
  ${EXTRA_LINK_LIBS}
)
target_link_libraries(bpftime-agent PRIVATE ${AGENT_RS_ARCHIVE})
if(BPFTIME_ENABLE_FRIDA)
  target_link_libraries(bpftime-agent PUBLIC
    ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a
    bpftime_frida_uprobe_attach_impl
  )
  target_compile_definitions(bpftime-agent PRIVATE BPFTIME_HAVE_FRIDA_ATTACH=1)
endif()
if(${BPFTIME_BUILD_WITH_LIBBPF})
  target_link_libraries(bpftime-agent PUBLIC bpftime_syscall_trace_attach_impl
    bpftime_kernel_user_map_impl)
endif()

if(TARGET bpftime_trap_uprobe_attach_impl)
  add_dependencies(bpftime-agent bpftime_trap_uprobe_attach_impl)
  target_include_directories(bpftime-agent PRIVATE ${TRAP_UPROBE_ATTACH_IMPL_INCLUDE})
  target_link_libraries(bpftime-agent PUBLIC bpftime_trap_uprobe_attach_impl)
  target_compile_definitions(bpftime-agent PRIVATE BPFTIME_HAVE_TRAP_UPROBE_ATTACH=1)
endif()
target_link_options(bpftime-agent PUBLIC "${AGENT_EXPORT_DYNAMIC}")

# Agent integration tests. The dlopen/uprobe cases instantiate the frida
# attach backend, whose compile definition and link dependency are guarded.
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(bpftime-agent-dlopen-helper
    test/assets/agent_dlopen_helper.c)
  target_link_libraries(bpftime-agent-dlopen-helper PRIVATE ${CMAKE_DL_LIBS})
  # Finds the target library next to it by bare name, as many plugins do.
  set_target_properties(bpftime-agent-dlopen-helper PROPERTIES
    BUILD_RPATH "$ORIGIN")
  add_library(bpftime-agent-dlopen-target SHARED
    test/assets/agent_dlopen_target.c)
  set_property(TARGET bpftime-agent-dlopen-target PROPERTY
    POSITION_INDEPENDENT_CODE ON)

  if(TARGET bpftime_text_segment_transformer AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    add_executable(bpftime-transformer-pthread-key-helper
      test/assets/transformer_pthread_key_helper.c)
    target_link_libraries(bpftime-transformer-pthread-key-helper PRIVATE pthread)
    set(_agent_transformer_expr "$<TARGET_FILE:bpftime_text_segment_transformer>")
    set(_transformer_pthread_helper_expr "$<TARGET_FILE:bpftime-transformer-pthread-key-helper>")
  endif()

  add_executable(bpftime_agent_tests
    test/test_agent_dlopen_uprobe.cpp test/test_process_filter.cpp)
  # Keep the in-process probe function large enough for Frida in Release.
  target_compile_options(bpftime_agent_tests PRIVATE -O0)
  foreach(_vm IN ITEMS llvm ubpf)
    if(TARGET bpftime_${_vm}_vm_obj)
      target_sources(bpftime_agent_tests PRIVATE
        $<TARGET_OBJECTS:bpftime_${_vm}_vm_obj>)
      target_link_libraries(bpftime_agent_tests PRIVATE bpftime_${_vm}_vm)
    endif()
  endforeach()
  if(BPFTIME_LLVM_JIT)
    target_link_options(bpftime_agent_tests PRIVATE -Wl,--export-dynamic)
  endif()

  # Match the closure of the former combined runtime test binary: the
  # always-built Linux attach impls complete the static/LLVM link closure.
  target_link_libraries(bpftime_agent_tests PRIVATE
    runtime bpftime_syscall_trace_attach_impl bpftime_perf_event_attach_impl
    ${AGENT_FILTER_RS_ARCHIVE} Catch2::Catch2WithMain spdlog::spdlog ${CMAKE_DL_LIBS})
  if(BPFTIME_ENABLE_FRIDA)
    target_compile_definitions(bpftime_agent_tests PRIVATE
      BPFTIME_HAVE_FRIDA_ATTACH=1)
    target_link_libraries(bpftime_agent_tests PRIVATE
      bpftime_frida_uprobe_attach_impl)
  endif()
  if(TARGET bpftime-verifier)
    target_link_libraries(bpftime_agent_tests PRIVATE bpftime-verifier)
  endif()
  if(TARGET bpftime_trap_uprobe_attach_impl)
    target_link_libraries(bpftime_agent_tests PRIVATE
      bpftime_trap_uprobe_attach_impl)
  endif()
  # The frida target keeps its own include tree PRIVATE, so the test that
  # includes frida headers directly names it; runtime and the trap target
  # propagate their include trees as PUBLIC usage requirements.
  target_include_directories(bpftime_agent_tests PRIVATE
    ${FRIDA_UPROBE_ATTACH_IMPL_INCLUDE} ${CMAKE_CURRENT_BINARY_DIR} ${AGENT_RS_GENERATED_DIR}
    "${CMAKE_SOURCE_DIR}/third_party/libbpf/include")
  add_dependencies(bpftime_agent_tests
    bpftime-agent bpftime_agent_filter_rs bpftime-agent-dlopen-helper bpftime-agent-dlopen-target)
  if(TARGET bpftime_text_segment_transformer AND
     CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
    add_dependencies(bpftime_agent_tests bpftime_text_segment_transformer
      bpftime-transformer-pthread-key-helper)
  endif()
  file(GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shm_allocation_test_paths.hpp"
    CONTENT "#define BPFTIME_AGENT_TRANSFORMER_LIBRARY \"${_agent_transformer_expr}\"\n#define BPFTIME_TRANSFORMER_PTHREAD_HELPER \"${_transformer_pthread_helper_expr}\"\n#define BPFTIME_AGENT_LIBRARY \"$<TARGET_FILE:bpftime-agent>\"\n#define BPFTIME_AGENT_DLOPEN_HELPER \"$<TARGET_FILE:bpftime-agent-dlopen-helper>\"\n#define BPFTIME_AGENT_DLOPEN_TARGET_LIB \"$<TARGET_FILE:bpftime-agent-dlopen-target>\"\n")
  add_test(NAME bpftime_agent_tests COMMAND bpftime_agent_tests)
endif()
