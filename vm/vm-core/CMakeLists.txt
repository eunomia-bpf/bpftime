cmake_minimum_required(VERSION 3.15)

add_library(bpftime_vm STATIC ./src/ebpf-vm.cpp)

target_include_directories(bpftime_vm PRIVATE ./include INTERFACE ./include)


# vm-core is the backend-agnostic ebpf_* C API over the vm_compat factory
# registry; concrete VM backends are linked by the assembly targets.
add_dependencies(bpftime_vm bpftime_vm_compat spdlog)
target_link_libraries(bpftime_vm PUBLIC bpftime_vm_compat spdlog)

