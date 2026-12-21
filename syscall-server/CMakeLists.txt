project(
    "bpftime-syscall-polyfill"
    VERSION 0.9.0
    LANGUAGES C CXX
)

get_directory_property(runtime_archive DIRECTORY ../runtime DEFINITION RUST_RS_ARCHIVE)
get_directory_property(triple DIRECTORY ../runtime DEFINITION RUST_RS_TARGET_TRIPLE)
get_directory_property(cargo_args DIRECTORY ../runtime DEFINITION RUST_RS_TARGET_FLAG)
file(GLOB_RECURSE sources CONFIGURE_DEPENDS src/*.rs)
# Accept the cache variable and the quoted C++ definition used by existing builds.
set(default_log "${DEFAULT_LOGGER_OUTPUT_PATH}")
if(NOT DEFINED DEFAULT_LOGGER_OUTPUT_PATH)
  separate_arguments(flags UNIX_COMMAND "${CMAKE_CXX_FLAGS}")
  foreach(flag IN LISTS flags)
    if(flag MATCHES "^-DDEFAULT_LOGGER_OUTPUT_PATH=(.*)$")
      string(REGEX REPLACE "^\"(.*)\"$" "\\1" default_log "${CMAKE_MATCH_1}")
    endif()
  endforeach()
endif()

# Ordinary consumers must never acquire the preload constructor or override
# libc startup. The failure suite links the notifier without the interposer.
function(syscall_archive target)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/${target})
  set(archive ${dir}/${triple}/release/libbpftime_syscall_server_rs.a)
  add_custom_command(OUTPUT ${archive}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
            "DEFAULT_LOGGER_OUTPUT_PATH=${default_log}"
            CARGO_TARGET_DIR=${dir} CC=${CMAKE_C_COMPILER}
            ${CARGO_EXECUTABLE} build --release --locked --offline ${cargo_args} ${ARGN}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS ../runtime/src/ffi.rs ../runtime/src/handler/table.rs Cargo.toml Cargo.lock build.rs ${sources} ../cmake/generate_syscall_id_table.sh
    VERBATIM)
  add_custom_target(bpftime_${target} DEPENDS ${archive})
  add_library(${target} STATIC IMPORTED GLOBAL)
  set_property(TARGET ${target} PROPERTY IMPORTED_LOCATION ${archive})
  add_dependencies(${target} bpftime_${target})
endfunction()
syscall_archive(syscall_rs --no-default-features)
if(BPFTIME_LLVM_JIT)
  list(APPEND features --features llvm)
endif()
if(ENABLE_EBPF_VERIFIER)
  list(APPEND features --features verifier)
endif()
if(BPFTIME_ENABLE_CUDA_ATTACH)
  list(APPEND features --features cuda)
endif()
if(BPFTIME_ENABLE_ROCM_ATTACH)
  list(APPEND features --features rocm)
endif()
syscall_archive(syscall_preload_rs ${features})

# Neither the C++ compiler backend nor the optional verifier may become a
# startup dependency of the preload object. Package their existing archives
# together behind their C entry points only for builds that need them.
if(BPFTIME_LLVM_JIT OR ENABLE_EBPF_VERIFIER)
  add_library(bpftime-syscall-backends MODULE syscall-server.version)
  set_target_properties(bpftime-syscall-backends PROPERTIES LINKER_LANGUAGE CXX
    CXX_VISIBILITY_PRESET default)
  target_link_options(bpftime-syscall-backends PRIVATE -Wl,-z,defs)
  if(BPFTIME_LLVM_JIT)
    target_link_options(bpftime-syscall-backends PRIVATE -Wl,-u,register_llvm_vm_factory)
    target_link_libraries(bpftime-syscall-backends PRIVATE bpftime_llvm_vm)
  endif()
  if(ENABLE_EBPF_VERIFIER)
    target_link_options(bpftime-syscall-backends PRIVATE -Wl,-u,bpftime_verify_program)
    target_link_libraries(bpftime-syscall-backends PRIVATE bpftime-verifier)
  endif()
endif()

add_library(bpftime-syscall-server SHARED syscall-server.version)
add_dependencies(bpftime-syscall-server bpftime_perf_event_attach_impl bpftime_vm bpftime_runtime_rs)
set_target_properties(bpftime-syscall-server PROPERTIES LINKER_LANGUAGE C
  LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/syscall-server.version)
if(TARGET bpftime-syscall-backends)
  add_dependencies(bpftime-syscall-server bpftime-syscall-backends)
endif()
# Take only the native objects, without the C++ consumers' usage requirements.
target_link_options(bpftime-syscall-server PRIVATE
  -Wl,-u,bpftime_syscall_server__dispatch_raw_syscall -Wl,-z,defs
  -Wl,--wrap=isatty -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/syscall-server.version)
target_link_libraries(bpftime-syscall-server PRIVATE syscall_preload_rs
  $<TARGET_FILE:bpftime_perf_event_attach_impl> ${runtime_archive}
  $<TARGET_FILE:bpftime_vm> atomic pthread m dl rt)
if(BPFTIME_ENABLE_CUDA_ATTACH OR BPFTIME_ENABLE_ROCM_ATTACH)
  target_link_libraries(bpftime-syscall-server PRIVATE runtime)
  set_property(TARGET bpftime-syscall-server PROPERTY LINKER_LANGUAGE CXX)
endif()
if(BPFTIME_UBPF_JIT)
  target_link_libraries(bpftime-syscall-server PRIVATE bpftime_ubpf_vm)
endif()
if(BPFTIME_BUILD_WITH_LIBBPF)
  add_dependencies(bpftime-syscall-server bpftime_kernel_user_map_impl)
  target_link_libraries(bpftime-syscall-server PRIVATE
    -Wl,--whole-archive $<TARGET_FILE:bpftime_kernel_user_map_impl> -Wl,--no-whole-archive
    ${LIBBPF_LIBRARIES} elf z)
endif()

set(server_tests ${CMAKE_CURRENT_SOURCE_DIR}/../runtime/integration/syscall-server)

# Intercept raw kernel calls in the failure suite.
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|ARM64)$")
  syscall_archive(syscall_notifier_rs --no-default-features --features notifier)
  add_executable(bpftime_seccomp_failure_tests
      ${server_tests}/test_seccomp_failure.cc)
  target_include_directories(bpftime_seccomp_failure_tests PRIVATE
    "../runtime/include"
    ${SPDLOG_INCLUDE}
    ${PERF_EVENT_ATTACH_IMPL_INCLUDE}
  )
  target_link_libraries(bpftime_seccomp_failure_tests PRIVATE
    syscall_notifier_rs runtime Catch2::Catch2WithMain spdlog::spdlog)
  target_link_options(bpftime_seccomp_failure_tests PRIVATE
    -Wl,--wrap=pthread_create -Wl,--wrap=pthread_detach)
  add_test(NAME bpftime_seccomp_failure_tests COMMAND bpftime_seccomp_failure_tests)
endif()

# Rootless map_files resolution: fallback/validation logic plus a live
# /proc/<pid>/map_files range exercised without CAP_SYS_ADMIN. Links the real
# raw-syscall archive instead of the --wrap seams used above.
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(bpftime_rootless_map_files_tests
      ${server_tests}/test_rootless_map_files.cc)
  target_include_directories(bpftime_rootless_map_files_tests PRIVATE
    "../runtime/include"
    ${SPDLOG_INCLUDE}
  )
  target_link_libraries(bpftime_rootless_map_files_tests PRIVATE
      syscall_rs runtime bpftime_perf_event_attach_impl Catch2::Catch2WithMain spdlog::spdlog)
  add_test(NAME bpftime_rootless_map_files_tests
           COMMAND bpftime_rootless_map_files_tests)
endif()

# ---------------------------------------------------------------------------
# Architecture guard: fail configure if the syscall server regains a
# Frida/Capstone-bearing attach/ dependency. It greps the actual sources.
# bpftime_perf_event_attach_impl is the one allowed target and its headers are
# bare-name includes, so any attach target name or attach/ include path in a
# source is a violation.
# ---------------------------------------------------------------------------
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  file(GLOB _syscall_server_sources
       CONFIGURE_DEPENDS
       "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp"
       "${CMAKE_CURRENT_SOURCE_DIR}/*.hpp"
       "${CMAKE_CURRENT_SOURCE_DIR}/*.h" ${sources})
  # Plain substrings checked with string(FIND), not regex: regex tokens such
  # as [^\n] get mangled when expanded out of a CMake list in foreach. These
  # are real code dependencies (include directives, CMake target names and
  # C symbols); documentation comments that only mention the words are fine.
  # Cross-directory includes into attach/, Frida/Capstone-bearing targets and
  # frida/capstone C symbols are violations.
  set(_forbidden_substrings
      "bpftime_syscall_trace_attach_impl"
      "bpftime_frida_uprobe_attach_impl"
      "bpftime_base_attach_impl"
      "frida_gum"
      "gum_interceptor"
      "capstone.h")
  foreach(_src ${_syscall_server_sources})
    file(READ "${_src}" _contents)
    string(FIND "${_contents}" "#include \"../attach/" _attach_inc)
    string(FIND "${_contents}" "#include \"attach/" _attach_inc2)
    if(NOT _attach_inc EQUAL -1 OR NOT _attach_inc2 EQUAL -1)
      message(FATAL_ERROR
        "Architecture violation: ${_src} includes a header from attach/. "
        "bpftime-syscall-server must stay self-contained.")
    endif()
    foreach(_needle ${_forbidden_substrings})
      string(FIND "${_contents}" "${_needle}" _hit)
      if(NOT _hit EQUAL -1)
        message(FATAL_ERROR
          "Architecture violation: ${_src} contains forbidden dependency "
          "'${_needle}'. bpftime-syscall-server must stay self-contained with "
          "zero attach/frida/capstone dependency. See the invariant comment "
          "at the top of this CMakeLists.txt.")
      endif()
    endforeach()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# Component tests for the syscall polyfill, local epoll emulation and the
# rootless seccomp entry. They lived in runtime/unit-test until the runtime
# test tree was restricted to runtime-only behavior.
# ---------------------------------------------------------------------------
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  if(NOT CMAKE_CROSSCOMPILING)
    find_program(RUSTC_EXECUTABLE rustc HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
    set(load_test ${CMAKE_CURRENT_BINARY_DIR}/prog_load)
    add_custom_command(OUTPUT ${load_test}
      COMMAND ${RUSTC_EXECUTABLE} --edition 2021 ${CMAKE_CURRENT_SOURCE_DIR}/test/prog_load.rs -o ${load_test}
      DEPENDS test/prog_load.rs VERBATIM)
    add_custom_target(bpftime_prog_load_test ALL DEPENDS ${load_test} bpftime-syscall-server)
    string(RANDOM LENGTH 12 load_id)
    add_test(NAME bpftime_prog_load_errno COMMAND ${load_test})
    set_tests_properties(bpftime_prog_load_errno PROPERTIES ENVIRONMENT
      "LD_PRELOAD=$<TARGET_FILE:bpftime-syscall-server>;BPFTIME_GLOBAL_SHM_NAME=bpftime-load-${load_id};BPFTIME_MAX_FD_COUNT=128")
  endif()
  syscall_archive(syscall_context_rs --no-default-features --features context)
  set(_syscall_server_test_sources
      ${server_tests}/test_epoll.cc
      ${server_tests}/test_mocked_file_fd.cc
      ${server_tests}/test_handle_fd_reservation.cc
      ${server_tests}/test_memfd_create.cc
      ${server_tests}/test_tracepoint_id.cc
      ${server_tests}/test_prog_test_run.cc)

  # These translation units moved from runtime/unit-test, which was configured
  # only for BPFTIME_BUILD_WITH_LIBBPF builds; keep that original gate.
  if(BPFTIME_BUILD_WITH_LIBBPF)
    list(APPEND _syscall_server_test_sources
      ${server_tests}/test_synthetic_kallsyms.cc
      ${server_tests}/test_system_analysis_ptregs.cc
      ../attach/perf_event_attach_impl/test/test_software_perf_event.cpp)
  endif()

  # The rootless USER_NOTIF entry and its cBPF fast path are x86_64-only;
  # unset helper-path variables expand to empty strings in file(GENERATE).
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    list(APPEND _syscall_server_test_sources
      ${server_tests}/test_rootless_seccomp_constructor.cc
      ${server_tests}/test_seccomp_fastpath.cc
      ${server_tests}/test_dup3_equal_fd.cc)
    add_executable(bpftime-rootless-custom-start-helper
      ${server_tests}/assets/rootless_start_helper.c)
    target_compile_definitions(bpftime-rootless-custom-start-helper PRIVATE BPFTIME_CUSTOM_START=1)
    target_link_options(bpftime-rootless-custom-start-helper PRIVATE -nostartfiles)
    add_executable(bpftime-rootless-normal-start-helper
      ${server_tests}/assets/rootless_start_helper.c)
    target_link_libraries(bpftime-rootless-normal-start-helper PRIVATE ${CMAKE_DL_LIBS} pthread)
    set_property(TARGET bpftime-rootless-custom-start-helper
                             bpftime-rootless-normal-start-helper
                 PROPERTY C_STANDARD 99)
    add_executable(bpftime-seccomp-fastpath-test-helper
      ${server_tests}/assets/seccomp_fastpath_helper.c)
    set_property(TARGET bpftime-seccomp-fastpath-test-helper
                 PROPERTY C_STANDARD 11)
    set(_rootless_custom_helper_expr "$<TARGET_FILE:bpftime-rootless-custom-start-helper>")
    set(_rootless_normal_helper_expr "$<TARGET_FILE:bpftime-rootless-normal-start-helper>")
    set(_seccomp_fastpath_helper_expr "$<TARGET_FILE:bpftime-seccomp-fastpath-test-helper>")
  endif()
  add_executable(bpftime-runtime-options-test-helper
    ${server_tests}/assets/runtime_options_test_helper.c)
  set_property(TARGET bpftime-runtime-options-test-helper PROPERTY C_STANDARD 99)
  add_executable(bpftime_syscall_server_tests ${_syscall_server_test_sources})
  if(BPFTIME_LLVM_JIT)
    target_link_options(bpftime_syscall_server_tests PRIVATE -Wl,--export-dynamic)
  endif()
  target_link_options(bpftime_syscall_server_tests PRIVATE
    -Wl,--wrap=dlsym -Wl,--wrap=bpftime_perf_event_raw)
  target_link_libraries(bpftime_syscall_server_tests PRIVATE
    syscall_context_rs runtime atomic
    bpftime_syscall_trace_attach_impl
    bpftime_perf_event_attach_impl
    Catch2::Catch2WithMain spdlog::spdlog ${CMAKE_DL_LIBS})
  if(BPFTIME_BUILD_WITH_LIBBPF)
    target_link_libraries(bpftime_syscall_server_tests PRIVATE bpftime_kernel_user_map_impl)
  endif()
  # runtime, Catch2 and the attach libraries carry their include trees as
  # PUBLIC usage requirements; only local and generated headers are local.
  target_include_directories(bpftime_syscall_server_tests PRIVATE
    ${CMAKE_CURRENT_BINARY_DIR}
    ${CMAKE_SOURCE_DIR}/runtime/unit-test)
  add_dependencies(bpftime_syscall_server_tests bpftime-syscall-server
    bpftime-runtime-options-test-helper)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    add_dependencies(bpftime_syscall_server_tests bpftime-rootless-custom-start-helper bpftime-rootless-normal-start-helper bpftime-seccomp-fastpath-test-helper)
  endif()
  file(GENERATE
    OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/shm_allocation_test_paths.hpp"
    CONTENT "#define BPFTIME_SYSCALL_SERVER_LIBRARY \"$<TARGET_FILE:bpftime-syscall-server>\"\n#define BPFTIME_ROOTLESS_CUSTOM_START_HELPER \"${_rootless_custom_helper_expr}\"\n#define BPFTIME_ROOTLESS_NORMAL_START_HELPER \"${_rootless_normal_helper_expr}\"\n#define BPFTIME_SECCOMP_FASTPATH_TEST_HELPER \"${_seccomp_fastpath_helper_expr}\"\n")
  add_test(NAME bpftime_syscall_server_tests
           COMMAND bpftime_syscall_server_tests)
endif()
