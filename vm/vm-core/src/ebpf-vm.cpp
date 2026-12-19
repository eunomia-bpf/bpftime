#include "ebpf-vm.h"
#include <bpftime_vm_compat.hpp>
#include <cstring>
#include <memory>

extern "C" ebpf_vm *ebpf_create(const char *vm_name_str)
{
	if (!vm_name_str)
		return nullptr;
	auto vm_instance =
		bpftime::vm::compat::create_vm_instance(std::string(vm_name_str));
	if (!vm_instance)
		return nullptr;
	auto vm = new ebpf_vm;
	vm->vm_name = vm_name_str;
	vm->vm_instance = std::move(vm_instance);
	return vm;
}

extern "C" const char *ebpf_get_vm_name(struct ebpf_vm *vm)
{
	return vm ? vm->vm_name.c_str() : nullptr;
}

extern "C" void ebpf_destroy(struct ebpf_vm *vm)
{
	delete vm;
}

extern "C" bool ebpf_toggle_bounds_check(struct ebpf_vm *vm, bool enable)
{
	if (!vm || !vm->vm_instance)
		return false;
	return vm->vm_instance->toggle_bounds_check(enable);
}

extern "C" void
ebpf_set_error_print(struct ebpf_vm *vm,
		     int (*error_printf)(FILE *stream, const char *format, ...))
{
	if (vm && vm->vm_instance)
		vm->vm_instance->register_error_print_callback(error_printf);
}

extern "C" int ebpf_register(struct ebpf_vm *vm, unsigned int index,
			     const char *name, void *fn)
{
	if (!vm || !vm->vm_instance)
		return -1;
	return vm->vm_instance->register_external_function(index, name, fn);
}

extern "C" int ebpf_register_data_bounds_check(
	struct ebpf_vm *vm,
	bool (*fn)(void *context, uint64_t addr, uint64_t size), void *context)
{
	if (!vm || !vm->vm_instance)
		return -1;
	return vm->vm_instance->register_data_bounds_check(fn, context);
}

extern "C" int ebpf_load(struct ebpf_vm *vm, const void *code,
			 uint32_t code_len, char **errmsg)
{
	if (!vm || !vm->vm_instance) {
		if (errmsg)
			*errmsg = strdup("VM instance is null");
		return -1;
	}
	int err = vm->vm_instance->load_code(code, code_len);
	if (err < 0 && errmsg) {
		*errmsg = strdup(vm->vm_instance->get_error_message().c_str());
	}
	return err;
}

extern "C" void ebpf_unload_code(struct ebpf_vm *vm)
{
	if (vm && vm->vm_instance)
		vm->vm_instance->unload_code();
}

extern "C" int ebpf_exec(const struct ebpf_vm *vm, void *mem, size_t mem_len,
			 uint64_t *bpf_return_value)
{
	if (!vm || !vm->vm_instance || !bpf_return_value)
		return -1;
	return vm->vm_instance->exec(mem, mem_len, *bpf_return_value);
}

extern "C" ebpf_jit_fn ebpf_compile(struct ebpf_vm *vm, char **errmsg)
{
	if (!vm || !vm->vm_instance) {
		if (errmsg)
			*errmsg = strdup("VM instance is null");
		return nullptr;
	}
	auto func = vm->vm_instance->compile();
	if (!func && errmsg)
		*errmsg = strdup(vm->vm_instance->get_error_message().c_str());
	return func.value_or(nullptr);
}

extern "C" void ebpf_set_lddw_helpers(struct ebpf_vm *vm,
				      uint64_t (*map_by_fd)(uint32_t),
				      uint64_t (*map_by_idx)(uint32_t),
				      uint64_t (*map_val)(uint64_t),
				      uint64_t (*var_addr)(uint32_t),
				      uint64_t (*code_addr)(uint32_t))
{
	if (vm && vm->vm_instance)
		vm->vm_instance->set_lddw_helpers(map_by_fd, map_by_idx,
						  map_val, var_addr, code_addr);
}

extern "C" int ebpf_set_unwind_function_index(struct ebpf_vm *vm,
					      unsigned int idx)
{
	if (!vm || !vm->vm_instance)
		return -1;
	return vm->vm_instance->set_unwind_function_index(idx);
}

extern "C" int ebpf_set_pointer_secret(struct ebpf_vm *vm, uint64_t secret)
{
	if (!vm || !vm->vm_instance)
		return -1;
	return vm->vm_instance->set_pointer_secret(secret);
}

ebpf_jit_fn ebpf_load_aot_object(struct ebpf_vm *vm, const void *buf,
				 size_t buf_len)
{
	if (!vm || !vm->vm_instance)
		return nullptr;
	std::vector<uint8_t> buf_vec((uint8_t *)buf, (uint8_t *)buf + buf_len);
	auto func = vm->vm_instance->load_aot_object(buf_vec);
	return func.value_or(nullptr);
}
