cmake_minimum_required(VERSION 3.15)

add_library(bpftime_vm STATIC src/ebpf-vm.c)
set_target_properties(bpftime_vm PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
target_link_libraries(bpftime_vm PUBLIC bpftime_vm_compat)
