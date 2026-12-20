add_library(bpftime_llvm_vm_obj OBJECT compat_llvm.cpp)

target_compile_features(bpftime_llvm_vm_obj PRIVATE cxx_std_20)
target_link_libraries(bpftime_llvm_vm_obj PRIVATE bpftime_vm_compat llvmbpf_vm)

add_library(bpftime_llvm_vm STATIC $<TARGET_OBJECTS:bpftime_llvm_vm_obj>)
target_link_libraries(bpftime_llvm_vm PUBLIC bpftime_vm llvmbpf_vm)

if(BPFTIME_BUILD_WITH_LIBBPF)
  add_subdirectory(../../llvm-jit ${CMAKE_CURRENT_BINARY_DIR}/llvm-jit)
else()
  add_subdirectory(../../llvm-jit ${CMAKE_CURRENT_BINARY_DIR}/llvm-jit EXCLUDE_FROM_ALL)
endif()
