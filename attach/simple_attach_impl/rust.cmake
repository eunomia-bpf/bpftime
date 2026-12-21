# Link only the backend object and the builtins it actually needs.
function(attach_archive name entry)
  find_program(CARGO_EXECUTABLE cargo HINTS "$ENV{HOME}/.cargo/bin" REQUIRED)
  set(dir ${CMAKE_CURRENT_BINARY_DIR}/rust)
  if(APPLE)
    set(entry _${entry})
  elseif(CMAKE_CROSSCOMPILING)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)")
      set(triple aarch64-unknown-linux-gnu)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "riscv64")
      set(triple riscv64gc-unknown-linux-gnu)
    endif()
    if(triple)
      set(arch --target ${triple})
    endif()
  endif()
  file(GLOB_RECURSE sources CONFIGURE_DEPENDS src/*.rs build.rs)
  set(target bpftime_${name}_attach_impl)
  set(obj ${dir}/${name}.o)
  add_custom_command(OUTPUT ${obj}
    COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
            ${CARGO_EXECUTABLE} build -j6 --release --offline ${arch} --target-dir ${dir}
    COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,-u,${entry} -o ${obj}
            ${dir}/${triple}/release/libbpftime_${name}.a
    WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    DEPENDS Cargo.toml ${sources} ${ARGN} VERBATIM)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    add_custom_command(OUTPUT ${obj} APPEND COMMAND ${CMAKE_OBJCOPY}
      --wildcard --keep-global-symbol=bpftime_${name}_* ${obj})
  endif()
  add_library(${target} STATIC ${obj})
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE CXX)
  target_include_directories(${target} PUBLIC include)
  target_link_libraries(${target} PUBLIC bpftime_base_attach_impl)
endfunction()
