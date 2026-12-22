cmake_minimum_required(VERSION 3.18)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(ptxpass LANGUAGES C CXX)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
  if(NOT LLVM_DIR AND NOT DEFINED ENV{LLVM_DIR})
    execute_process(COMMAND llvm-config --cmakedir OUTPUT_VARIABLE LLVM_DIR
                    OUTPUT_STRIP_TRAILING_WHITESPACE)
  endif()
  file(GLOB_RECURSE llvmbpf_sources CONFIGURE_DEPENDS
    ../../../vm/llvm-jit/compiler/*.rs ../../../vm/llvm-jit/compiler/*.toml)
endif()
find_package(LLVM REQUIRED CONFIG)

set(dir ${CMAKE_CURRENT_BINARY_DIR})
set(obj ${dir}/ptxpass.o)
set(cargo_cmd ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS
    CARGO_TARGET_DIR=${dir}/rust cargo)
file(GLOB sources CONFIGURE_DEPENDS src/*.rs)
add_custom_command(OUTPUT ${obj}
  COMMAND ${cargo_cmd} build --release --locked --offline ${rust_target}
  COMMAND ${CMAKE_LINKER} -r -u ptx_process -u ptx_config -u ptx_request -u ptx_response
          -u ptx_parse -u ptx_matches -u ptx_drop -u ptx_filter -u ptx_compiled -u ptx_compile -u ptx_free
          -o ${obj} ${dir}/rust/${rust_triple}/release/libptxpass.a
  # Keep the unwind reference shared with the host's compiler builtins.
  COMMAND ${CMAKE_OBJCOPY} -R .llvmbc -R .llvmcmd --wildcard
          --keep-global-symbol=ptx_* --keep-global-symbol=DW.ref.rust_eh_personality ${obj}
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  DEPENDS Cargo.toml Cargo.lock ${sources} ${llvmbpf_sources} ../../../tools/bpftimetool/src/json.rs VERBATIM)
add_library(ptxpass_core STATIC compiler.cpp ${obj})
target_compile_features(ptxpass_core PRIVATE cxx_std_20)
target_include_directories(ptxpass_core SYSTEM PRIVATE ${LLVM_INCLUDE_DIRS})
target_link_libraries(ptxpass_core PRIVATE LLVMAsmParser LLVMNVPTXCodeGen LLVMPasses ${CMAKE_DL_LIBS} pthread m)

set(passes kprobe_entry kretprobe kprobe_memcapture)
foreach(pass IN LISTS passes)
  list(FIND passes ${pass} id)
  set(target ptxpass_${pass})
  add_library(${target} SHARED compiler.cpp)
  target_compile_definitions(${target} PRIVATE PASS_ID=${id})
  target_link_libraries(${target} PRIVATE ptxpass_core)
  set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${dir}/${target})
endforeach()

if(BPFTIME_ENABLE_UNIT_TESTING)
  add_test(NAME test_ptxpass COMMAND ${CMAKE_COMMAND} -E env PTXPASS_DIR=${dir}
           ${cargo_cmd} test --locked --offline WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
endif()
