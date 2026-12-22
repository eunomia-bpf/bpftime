include(../../cmake/cuda.cmake)
find_cuda()
add_subdirectory(pass)
foreach(pass kprobe_entry kretprobe kprobe_memcapture)
  list(APPEND passes $<TARGET_FILE:ptxpass_${pass}>)
endforeach()

list(JOIN passes ":" pass_paths)
set(dir ${CMAKE_CURRENT_BINARY_DIR})
set(obj ${dir}/rust/nv.o)
set(defaults "NV_PASSES=${pass_paths}"
    "NV_COMPILER=${dir}/ptx_compiler/libnv_attach_impl_ptx_compiler.so"
    "NV_GDRCOPY=$<BOOL:${BPFTIME_ENABLE_GDRCOPY}>")
file(GLOB sources CONFIGURE_DEPENDS src/*.rs)
list(APPEND sources trampoline_ptx.h ../common/tls.rs)
add_custom_command(OUTPUT ${obj}
  COMMAND ${CMAKE_COMMAND} -E env --unset=MAKEFLAGS --unset=MFLAGS ${defaults}
          ${cargo_build} bpftime-nv-attach-impl --target-dir ${dir}/rust
  COMMAND ${CMAKE_C_COMPILER} -r -nostdlib -Wl,-u,bpftime_cuda_factory -o ${obj}
          ${dir}/rust/${rust_triple}/release/libbpftime_nv_attach_impl.a
  COMMAND ${CMAKE_OBJCOPY} --remove-section=.llvmbc --remove-section=.llvmcmd
          --wildcard --keep-global-symbol=DW.ref.* --keep-global-symbol=bpftime_gpu_*
          --keep-global-symbol=bpftime_cuda_* --keep-global-symbol=nv_attach_impl_* ${obj}
  DEPENDS ${rust_workspace} Cargo.toml ${sources} VERBATIM)

# Keep the independently loaded compiler free of runtime and driver dependencies.
add_library(nv_attach_impl_ptx_compiler SHARED ${obj})
set_target_properties(nv_attach_impl_ptx_compiler PROPERTIES LINKER_LANGUAGE CXX
    LIBRARY_OUTPUT_DIRECTORY ${dir}/ptx_compiler)
file(GENERATE OUTPUT "${dir}/compiler.map" CONTENT "{ global: nv_attach_impl_*; local: *; };\n")
target_link_options(nv_attach_impl_ptx_compiler PRIVATE
    "LINKER:--gc-sections,--version-script=${dir}/compiler.map,-z,defs")
target_link_libraries(nv_attach_impl_ptx_compiler PRIVATE ${NVPTXCOMPILER_LIB})

add_library(bpftime_nv_attach_impl STATIC ${obj})
set_target_properties(bpftime_nv_attach_impl PROPERTIES LINKER_LANGUAGE CXX)
add_dependencies(bpftime_nv_attach_impl FridaGum nv_attach_impl_ptx_compiler)
target_include_directories(bpftime_nv_attach_impl INTERFACE ${CUDA_INCLUDE_PATH})
target_link_directories(bpftime_nv_attach_impl PUBLIC ${CUDA_LIBRARY_PATH})
target_link_libraries(bpftime_nv_attach_impl PRIVATE ptxpass_core ${FRIDA_GUM_INSTALL_DIR}/libfrida-gum.a
    PUBLIC ${CUDA_LIBS})
if(BPFTIME_BUILD_WITH_LIBBPF)
  add_dependencies(bpftime_nv_attach_impl libbpf)
  target_link_libraries(bpftime_nv_attach_impl PRIVATE ${LIBBPF_LIBRARIES} -lelf -lz)
endif()
# Retain strong overrides of the runtime's weak GPU hooks.
target_link_options(bpftime_nv_attach_impl INTERFACE
  "$<$<NOT:$<STREQUAL:$<TARGET_PROPERTY:NAME>,bpftime-agent>>:SHELL:-Wl,--whole-archive $<TARGET_FILE:bpftime_nv_attach_impl> -Wl,--no-whole-archive>")

if(BPFTIME_ENABLE_UNIT_TESTING AND NOT CMAKE_CROSSCOMPILING)
  set(test ${dir}/test/bpftime_nv_attach_rust_tests)
  set(lib $<TARGET_FILE_DIR:bpftime_test_runtime>)
  add_custom_command(OUTPUT ${test}
    COMMAND ${CMAKE_COMMAND} -E make_directory ${dir}/test
    COMMAND ${cargo_env} ${defaults} ${CARGO_EXECUTABLE} rustc ${cargo_options}
            -p bpftime-nv-attach-impl --target-dir ${dir}/rust --profile test --lib --
            --cfg native --emit=link=${test} -Lnative=${lib} -l bpftime_test_runtime
            "-Lnative=$<JOIN:${CUDA_LIBRARY_PATH},;-Lnative=>" -l cuda -l cudart -l stdc++
            "-C" "link-arg=-Wl,-rpath,${lib}:$<JOIN:${CUDA_LIBRARY_PATH},:>"
    DEPENDS bpftime_test_runtime ${rust_workspace} Cargo.toml ${sources} COMMAND_EXPAND_LISTS VERBATIM)
  add_custom_target(bpftime_nv_attach_rust_tests ALL DEPENDS ${test})
  add_test(NAME bpftime_nv_attach_rust_tests COMMAND ${test})
endif()
