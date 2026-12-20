#include "bpftime_vm_compat.h"
#include "compat_llvm.hpp"
#include "llvmbpf.hpp"
#include <cstring>
#include <new>

namespace
{
struct llvm_vm : ebpf_vm {
	mutable bpftime::llvmbpf_vm impl;
};

bpftime::llvmbpf_vm &backend(const ebpf_vm *vm)
{
	return static_cast<const llvm_vm *>(vm)->impl;
}

int load(ebpf_vm *vm, const void *code, uint32_t len, char **error)
{
	int rc = backend(vm).load_code(code, len);
	if (rc < 0)
		*error = strdup(backend(vm).get_error_message().c_str());
	return rc;
}

ebpf_jit_fn compile(ebpf_vm *vm, char **error)
{
	auto fn = backend(vm).compile();
	if (!fn)
		*error = strdup(backend(vm).get_error_message().c_str());
	return fn.value_or(nullptr);
}

ebpf_jit_fn load_aot(ebpf_vm *vm, const void *buf, size_t len)
{
	auto data = static_cast<const uint8_t *>(buf);
	return backend(vm)
		.load_aot_object({ data, data + len })
		.value_or(nullptr);
}

const bpftime_vm_ops ops = {
	.name = "llvm",
	.create = []() -> ebpf_vm * { return new (std::nothrow) llvm_vm; },
	.destroy = [](ebpf_vm *vm) { delete static_cast<llvm_vm *>(vm); },
	.register_helper =
		[](ebpf_vm *vm, unsigned id, const char *name, void *fn) {
			return backend(vm).register_external_function(id, name,
								      fn);
		},
	.load = load,
	.unload = [](ebpf_vm *vm) { backend(vm).unload_code(); },
	.exec =
		[](const ebpf_vm *vm, void *mem, size_t len, uint64_t *result) {
			return backend(vm).exec(mem, len, *result);
		},
	.compile = compile,
	.set_lddw =
		[](ebpf_vm *vm, bpftime_lddw_helpers h) {
			backend(vm).set_lddw_helpers(h.map_by_fd, h.map_by_idx,
						     h.map_val, h.var_addr,
						     h.code_addr);
		},
	.load_aot = load_aot,
};

__attribute__((constructor)) void register_llvm_vm_factory()
{
	bpftime_register_vm_factory(&ops);
}
} // namespace

std::vector<uint8_t> bpftime::compile_llvm_aot(const ebpf_vm *vm, bool print_ir)
{
	if (!vm || vm->ops != &ops)
		return {};
	return backend(vm).do_aot_compile(print_ir).value_or(
		std::vector<uint8_t>{});
}
