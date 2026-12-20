#pragma once

#include "ebpf-vm.h"
#include <vector>

namespace bpftime
{
std::vector<uint8_t> compile_llvm_aot(const ebpf_vm *vm, bool print_ir);
}
