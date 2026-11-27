add_library(bpftime-agent SHARED
  agent.cpp
)
if(APPLE)
  target_sources(bpftime-agent PRIVATE darwin_agent.cpp)
endif()
if(BPFTIME_ENABLE_AGENT_IPC_SERVER)
  target_compile_definitions(bpftime-agent PRIVATE BPFTIME_ENABLE_AGENT_IPC_SERVER=1)
endif()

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
    # Darwin ld has no --whole-archive; -force_load keeps the VM factory
    # constructor registration objects the same way.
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
  ../include
  ../../third_party/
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

# Link libraries. Darwin folds pthread and the dl* symbols into libSystem and
# ships no standalone libdl, so only libm is named explicitly there.
if(APPLE)
  set(AGENT_PLATFORM_LIBS -lm)
else()
  set(AGENT_PLATFORM_LIBS -lpthread -lm -ldl)
endif()
target_link_libraries(bpftime-agent
  PUBLIC
  runtime
  ${AGENT_PLATFORM_LIBS}
  spdlog::spdlog
  ${EXTRA_LINK_LIBS}
)
if(BPFTIME_ENABLE_FRIDA)
  target_link_libraries(bpftime-agent PUBLIC
    ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a
    bpftime_frida_uprobe_attach_impl
  )
  target_compile_definitions(bpftime-agent PRIVATE BPFTIME_HAVE_FRIDA_ATTACH=1)
endif()
if(${BPFTIME_BUILD_WITH_LIBBPF})
  target_link_libraries(bpftime-agent PUBLIC bpftime_syscall_trace_attach_impl)
endif()

if(TARGET bpftime_trap_uprobe_attach_impl)
  add_dependencies(bpftime-agent bpftime_trap_uprobe_attach_impl)
  target_include_directories(bpftime-agent PRIVATE ${TRAP_UPROBE_ATTACH_IMPL_INCLUDE})
  target_link_libraries(bpftime-agent PUBLIC bpftime_trap_uprobe_attach_impl)
  target_compile_definitions(bpftime-agent PRIVATE BPFTIME_HAVE_TRAP_UPROBE_ATTACH=1)
endif()
if(APPLE)
  target_link_options(bpftime-agent PUBLIC "-Wl,-export_dynamic")
else()
  target_link_options(bpftime-agent PUBLIC "-Wl,-export-dynamic")
endif()
