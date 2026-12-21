find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
get_filename_component(rust_root "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(rust_workspace ${rust_root}/Cargo.toml ${rust_root}/Cargo.lock)
if(CMAKE_CROSSCOMPILING)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)" OR ARCH STREQUAL "aarch64")
    set(rust_triple aarch64-unknown-linux-gnu)
  elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
    set(rust_triple riscv64gc-unknown-linux-gnu)
  endif()
  if(rust_triple)
    set(rust_target --target ${rust_triple})
  endif()
endif()
set(cargo_options --manifest-path ${rust_root}/Cargo.toml --locked --offline ${rust_target})
if(TEST_LCOV)
  # Keep unused VM entry points out of the standalone runtime test link.
  list(PREPEND CARGO_EXECUTABLE ${CMAKE_COMMAND} -E env
       "RUSTFLAGS=$ENV{RUSTFLAGS} -C instrument-coverage" CARGO_PROFILE_TEST_CODEGEN_UNITS=1)
  # Native final links need the same profile runtime as the Rust test binaries.
  execute_process(COMMAND rustc --print target-libdir ${rust_target}
                  OUTPUT_VARIABLE rust_libdir OUTPUT_STRIP_TRAILING_WHITESPACE)
  file(GLOB profiler "${rust_libdir}/libprofiler_builtins-*.rlib")
  set(rust_profile -Wl,-u,__llvm_profile_runtime ${profiler})
  # Preserve the profile filename when localizing Rust archive symbols.
  list(APPEND CMAKE_OBJCOPY --keep-global-symbol=__llvm_profile_filename)
endif()
set(cargo_build ${CARGO_EXECUTABLE} build ${cargo_options} --release -p)

# Pull only the backend entry point and its dependencies from the static archive.
function(attach_object name entry crate)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
  set(obj ${dir}/${name}.o)
  if(APPLE)
    set(entry _${entry})
    set(visibility -Wl,-keep_private_externs)
  endif()
  file(GLOB sources CONFIGURE_DEPENDS ${crate}/src/*.rs ${crate}/build.rs)
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS CC=${CMAKE_C_COMPILER}
            ${cargo_build} bpftime_${name} --target-dir ${dir}
    COMMAND ${CMAKE_C_COMPILER} -r -nostdlib ${visibility}
            -Wl,-u,${entry} -o ${obj}
            ${dir}/${rust_triple}/release/libbpftime_${name}.a
    DEPENDS ${rust_workspace} ${crate}/Cargo.toml ${sources} ../common/panic.rs ${ARGN}
    VERBATIM)
  set(obj ${obj} PARENT_SCOPE)
endfunction()

function(attach_archive name entry)
  attach_object(${name} ${entry} . ${ARGN})
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_custom_command(OUTPUT ${obj} APPEND COMMAND ${CMAKE_OBJCOPY}
      --wildcard --keep-global-symbol=bpftime_${name}_* ${obj})
  endif()
  set(target bpftime_${name}_attach_impl)
  add_library(${target} STATIC ${obj})
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
  target_include_directories(${target} PUBLIC include)
  target_link_libraries(${target} PUBLIC bpftime_base_attach_impl)
endfunction()
