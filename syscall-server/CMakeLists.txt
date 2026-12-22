project(
    "bpftime-syscall-polyfill"
    VERSION 0.9.0
    LANGUAGES C CXX
)

get_directory_property(runtime_archive DIRECTORY ../runtime DEFINITION RUST_RS_ARCHIVE)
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
# libc startup.
function(syscall_archive target)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/${target})
  set(archive ${dir}/${rust_triple}/release/libbpftime_syscall_server_rs.a)
  add_custom_command(OUTPUT ${archive}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
            "DEFAULT_LOGGER_OUTPUT_PATH=${default_log}"
            CARGO_TARGET_DIR=${dir} CC=${CMAKE_C_COMPILER}
            ${cargo_build} bpftime_syscall_server_rs ${ARGN}
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS ../runtime/src/ffi.rs ../runtime/src/handler/table.rs Cargo.toml ${rust_workspace} build.rs ${sources} ../cmake/generate_syscall_id_table.sh
    VERBATIM)
  add_custom_target(bpftime_${target} DEPENDS ${archive})
  add_library(${target} STATIC IMPORTED GLOBAL)
  set_property(TARGET ${target} PROPERTY IMPORTED_LOCATION ${archive})
  add_dependencies(${target} bpftime_${target})
endfunction()
if(BPFTIME_LLVM_JIT)
  list(APPEND features --features llvm)
endif()
syscall_archive(syscall_rs --no-default-features ${features})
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
  add_library(bpftime-syscall-backends MODULE backends.version)
  set_target_properties(bpftime-syscall-backends PROPERTIES LINKER_LANGUAGE CXX
    CXX_VISIBILITY_PRESET default LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/backends.version)
  # A loader may already use a different LLVM. Keep compiler symbols local.
  target_link_options(bpftime-syscall-backends PRIVATE -Wl,-z,defs
    -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/backends.version)
  if(BPFTIME_LLVM_JIT)
    set(aot_dir ${CMAKE_CURRENT_BINARY_DIR}/aot)
    set(aot_lib ${aot_dir}/${rust_triple}/release/libbpftime_aot.a)
    # llvmbpf_vm already links the target LLVM components. Override the
    # crate's native link discovery so it never queries host libraries.
    set(aot_target ${rust_triple})
    if(NOT aot_target)
      find_program(RUSTC_EXECUTABLE rustc HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
      execute_process(COMMAND ${RUSTC_EXECUTABLE} --print host-tuple
                      OUTPUT_VARIABLE aot_target OUTPUT_STRIP_TRAILING_WHITESPACE)
    endif()
    add_custom_command(OUTPUT ${aot_lib}
      COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
              ${cargo_build} bpftime_aot --features llvmbpf
              --config "target.${aot_target}.llvmbpf_vm.rustc-link-lib=[]"
              --target-dir ${aot_dir}
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
      DEPENDS aot/lib.rs aot/Cargo.toml ${rust_workspace} ../vm/vm-core/src/elf.rs
              ../vm/llvm-jit/src/lib.rs ../vm/llvm-jit/src/ffi.rs
      VERBATIM)
    add_custom_target(syscall_aot DEPENDS ${aot_lib})
    add_dependencies(bpftime-syscall-backends syscall_aot)
    target_link_options(bpftime-syscall-backends PRIVATE -Wl,-u,bpftime_compile_prog)
    target_link_libraries(bpftime-syscall-backends PRIVATE ${aot_lib} llvmbpf_vm)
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
  $<TARGET_FILE:bpftime_perf_event_attach_impl> ${runtime_archive} ${rust_profile}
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

if(BPFTIME_ENABLE_UNIT_TESTING AND BPFTIME_BUILD_WITH_LIBBPF)
  add_subdirectory(test)
endif()

# ---------------------------------------------------------------------------
# Architecture guard: fail configure if the syscall server regains a
# Frida/Capstone-bearing attach/ dependency. It greps the actual sources.
# The perf event backend exposes a C ABI and requires no attach headers.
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
# Test syscall emulation, local epoll and rootless seccomp.
if(BPFTIME_ENABLE_UNIT_TESTING AND CMAKE_SYSTEM_NAME STREQUAL "Linux"
   AND NOT CMAKE_CROSSCOMPILING)
  find_program(RUSTC_EXECUTABLE rustc HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
  set(load_test ${CMAKE_CURRENT_BINARY_DIR}/prog_load)
  add_custom_command(OUTPUT ${load_test}
    COMMAND ${RUSTC_EXECUTABLE} --edition 2021 ${CMAKE_CURRENT_SOURCE_DIR}/test/prog_load_test.rs -o ${load_test}
    DEPENDS test/prog_load_test.rs VERBATIM)
  add_custom_target(bpftime_prog_load_test ALL DEPENDS ${load_test} bpftime-syscall-server)
  string(RANDOM LENGTH 12 load_id)
  if(BPFTIME_LLVM_JIT AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|aarch64|ARM64|riscv64)$")
    add_executable(bpftime_aot_host test/aot.c)
    target_link_libraries(bpftime_aot_host PRIVATE runtime)
    add_dependencies(bpftime_prog_load_test bpftime_aot_host)
    set(load_host $<TARGET_FILE:bpftime_aot_host>)
  endif()
  add_test(NAME bpftime_prog_load_errno COMMAND ${load_test} ${load_host})
  set_tests_properties(bpftime_prog_load_errno PROPERTIES ENVIRONMENT
    "LD_PRELOAD=$<TARGET_FILE:bpftime-syscall-server>;BPFTIME_GLOBAL_SHM_NAME=bpftime-load-${load_id};BPFTIME_MAX_FD_COUNT=128")

  set(helpers bpftime-runtime-options-test-helper)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
    add_executable(bpftime-rootless-custom-start-helper
      test/assets/rootless_start_helper.c)
    target_compile_definitions(bpftime-rootless-custom-start-helper PRIVATE BPFTIME_CUSTOM_START=1)
    target_link_options(bpftime-rootless-custom-start-helper PRIVATE -nostartfiles)
    add_executable(bpftime-rootless-normal-start-helper
      test/assets/rootless_start_helper.c)
    target_link_libraries(bpftime-rootless-normal-start-helper PRIVATE ${CMAKE_DL_LIBS} pthread)
    set_property(TARGET bpftime-rootless-custom-start-helper
                             bpftime-rootless-normal-start-helper
                 PROPERTY C_STANDARD 99)
    add_executable(bpftime-seccomp-fastpath-test-helper
      test/assets/seccomp_fastpath_helper.c)
    set_property(TARGET bpftime-seccomp-fastpath-test-helper
                 PROPERTY C_STANDARD 11)
    list(APPEND helpers bpftime-rootless-custom-start-helper
      bpftime-rootless-normal-start-helper bpftime-seccomp-fastpath-test-helper)
  endif()
  add_executable(bpftime-runtime-options-test-helper test/assets/runtime_options_test_helper.c)
  set_property(TARGET bpftime-runtime-options-test-helper PROPERTY C_STANDARD 99)

  # Exercise dispatch in-process without interposing on the test harness.
  set(libs bpftime_perf_event_attach_impl bpftime_syscall_trace_attach_impl bpftime_vm)
  if(BPFTIME_UBPF_JIT)
    list(APPEND libs bpftime_ubpf_vm)
  endif()
  if(BPFTIME_LLVM_JIT)
    list(APPEND libs bpftime-syscall-backends)
  endif()
  set(args "-Wl,--wrap=bpftime_perf_event_raw,--wrap=dlsym,--start-group ${runtime_archive}")
  foreach(lib IN LISTS libs)
    string(APPEND args " $<TARGET_FILE:${lib}>")
  endforeach()
  string(APPEND args " -Wl,--end-group -latomic -lrt -lgcc -lc")
  if(TEST_LCOV)
    string(APPEND args " -lgcov")
  endif()
  set(rsp ${CMAKE_CURRENT_BINARY_DIR}/syscall.rsp)
  file(GENERATE OUTPUT ${rsp} CONTENT "${args}")
  set(cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
      "BPFTIME_TEST_RSP=${rsp}" "BPFTIME_TEST_LIB=$<TARGET_FILE:bpftime-syscall-server>"
      ${CARGO_EXECUTABLE} test ${cargo_options} -p bpftime_syscall_server_rs
      --no-default-features --features context,notifier --lib
      --target-dir ${CMAKE_CURRENT_BINARY_DIR}/tests)
  add_custom_target(bpftime_syscall_server_tests ALL COMMAND ${cmd} --no-run
    DEPENDS bpftime-syscall-server ${helpers} ${libs} VERBATIM)
  add_test(NAME bpftime_syscall_server_tests COMMAND ${cmd} -- --test-threads=1)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64|aarch64|ARM64|arm64)$")
    add_custom_target(bpftime_seccomp_failure_tests DEPENDS bpftime_syscall_server_tests)
    add_test(NAME bpftime_seccomp_failure_tests COMMAND ${cmd} seccomp_notifier::)
  endif()
endif()
