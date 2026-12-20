add_executable(
    bpftime-cli-cpp
    main.cpp
)

set_target_properties(bpftime-cli-cpp PROPERTIES OUTPUT_NAME "bpftime")

if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND BPFTIME_ENABLE_UNIT_TESTING AND
   TARGET bpftime-syscall-server)
  add_executable(bpftime_cli_tool_tests test_cli.cpp)
  target_link_libraries(bpftime_cli_tool_tests PRIVATE Catch2::Catch2WithMain pthread)
  target_compile_definitions(bpftime_cli_tool_tests PRIVATE
    BPFTIME_CLI_BINARY="$<TARGET_FILE:bpftime-cli-cpp>"
    BPFTIME_SYSCALL_SERVER_LIBRARY="$<TARGET_FILE:bpftime-syscall-server>")
  add_dependencies(bpftime_cli_tool_tests bpftime-cli-cpp bpftime-syscall-server)
  if(TARGET bpftime-agent)
    target_compile_definitions(bpftime_cli_tool_tests PRIVATE
      BPFTIME_AGENT_LIBRARY="$<TARGET_FILE:bpftime-agent>")
    add_dependencies(bpftime_cli_tool_tests bpftime-agent)
  endif()
  add_test(NAME bpftime_cli_tool_tests COMMAND bpftime_cli_tool_tests)
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  # Embedded into the CLI; see frida_bootstrap.c.
  add_library(bpftime-frida-bootstrap SHARED frida_bootstrap.c)
  target_link_libraries(bpftime-frida-bootstrap PRIVATE ${CMAKE_DL_LIBS})
  set(BPFTIME_FRIDA_BOOTSTRAP_DIR "${CMAKE_CURRENT_BINARY_DIR}/frida-bootstrap")
  set_target_properties(bpftime-frida-bootstrap PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${BPFTIME_FRIDA_BOOTSTRAP_DIR}")
  set(BPFTIME_FRIDA_BOOTSTRAP
    "${BPFTIME_FRIDA_BOOTSTRAP_DIR}/${CMAKE_SHARED_LIBRARY_PREFIX}bpftime-frida-bootstrap${CMAKE_SHARED_LIBRARY_SUFFIX}")
  add_dependencies(bpftime-cli-cpp bpftime-frida-bootstrap)
  target_compile_definitions(bpftime-cli-cpp PRIVATE
    BPFTIME_FRIDA_BOOTSTRAP="${BPFTIME_FRIDA_BOOTSTRAP}")
  set_property(SOURCE main.cpp APPEND PROPERTY
    OBJECT_DEPENDS "${BPFTIME_FRIDA_BOOTSTRAP}")
endif()
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|amd64|AMD64)$")
  target_sources(bpftime-cli-cpp PRIVATE static_loader.cpp)
  target_link_libraries(bpftime-cli-cpp PRIVATE elf)
  target_link_options(bpftime-cli-cpp PRIVATE "-Wl,--wrap=ptrace")
  if(BPFTIME_ENABLE_UNIT_TESTING AND TARGET bpftime-syscall-server)
    add_subdirectory(static-loader-client)
    add_library(bpftime-static-loader-fault SHARED test_static_loader_fault.c)
    set_target_properties(bpftime-static-loader-fault PROPERTIES
      OUTPUT_NAME bpftime-syscall-server
      LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/static-loader-fault")
    target_compile_definitions(bpftime_cli_tool_tests PRIVATE
      BPFTIME_STATIC_LOADER_CLIENT="$<TARGET_FILE:bpftime-static-loader-client>"
      BPFTIME_STATIC_LOADER_FAULT="$<TARGET_FILE:bpftime-static-loader-fault>")
    add_dependencies(bpftime_cli_tool_tests
      bpftime-static-loader-client bpftime-static-loader-fault)
  endif()
endif()

target_include_directories(bpftime-cli-cpp PRIVATE ${FRIDA_CORE_INSTALL_DIR} ${SPDLOG_INCLUDE} ${argparse_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/../../agent ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/include ${CMAKE_CURRENT_SOURCE_DIR}/../../runtime/src ${CMAKE_CURRENT_SOURCE_DIR}/../../vm/vm-core/include)
target_link_libraries(bpftime-cli-cpp PRIVATE spdlog::spdlog ${FRIDA_CORE_INSTALL_DIR}/libfrida-core.a argparse spdlog::spdlog bpftime_vm_compat runtime)
# Link the VM compat static libs exactly once via runtime to avoid duplicate symbols
if(${BPFTIME_UBPF_JIT})
  add_dependencies(bpftime-cli-cpp bpftime_ubpf_vm)
  target_link_options(bpftime-cli-cpp PUBLIC "-Wl,--whole-archive" "$<TARGET_FILE:bpftime_ubpf_vm>" "-Wl,--no-whole-archive")
  target_link_libraries(bpftime-cli-cpp PUBLIC bpftime_ubpf_vm)
endif()
if(${BPFTIME_LLVM_JIT})
  add_dependencies(bpftime-cli-cpp bpftime_llvm_vm llvmbpf_vm)
  target_sources(bpftime-cli-cpp PRIVATE $<TARGET_OBJECTS:bpftime_llvm_vm_obj>)
  target_link_libraries(bpftime-cli-cpp PUBLIC bpftime_llvm_vm)
endif()
set_property(TARGET bpftime-cli-cpp PROPERTY CXX_STANDARD 20)

target_compile_definitions(bpftime-cli-cpp PRIVATE _GNU_SOURCE)

add_dependencies(bpftime-cli-cpp spdlog::spdlog FridaCore argparse spdlog runtime bpftime_vm bpftime_vm_compat)

install(TARGETS bpftime-cli-cpp CONFIGURATIONS Release Debug RelWithDebInfo DESTINATION ~/.bpftime)
