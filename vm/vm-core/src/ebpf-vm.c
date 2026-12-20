#define _POSIX_C_SOURCE 200809L
#include "bpftime_vm_compat.h"
#include <stdlib.h>
#include <string.h>

static const struct bpftime_vm_ops *factories[8];

static const struct bpftime_vm_ops **factory_slot(const char *name)
{
	for (size_t i = 0; i < sizeof(factories) / sizeof(*factories); i++) {
		if (!factories[i] || !strcmp(factories[i]->name, name))
			return &factories[i];
	}
	return NULL;
}

int bpftime_register_vm_factory(const struct bpftime_vm_ops *ops)
{
	if (!ops || !ops->name || !*ops->name || !ops->create)
		return -1;
	const struct bpftime_vm_ops **slot = factory_slot(ops->name);
	if (!slot)
		return -1;
	*slot = ops;
	return 0;
}

struct ebpf_vm *ebpf_create(const char *name)
{
	const struct bpftime_vm_ops **slot = name ? factory_slot(name) : NULL;
	if (!slot || !*slot)
		return NULL;
	struct ebpf_vm *vm = (*slot)->create();
	if (vm)
		vm->ops = *slot;
	return vm;
}

const char *ebpf_get_vm_name(struct ebpf_vm *vm)
{
	return vm ? vm->ops->name : NULL;
}

void ebpf_destroy(struct ebpf_vm *vm)
{
	if (vm)
		vm->ops->destroy(vm);
}

bool ebpf_toggle_bounds_check(struct ebpf_vm *vm, bool enable)
{
	return vm && vm->ops->toggle_bounds &&
	       vm->ops->toggle_bounds(vm, enable);
}

void ebpf_set_error_print(struct ebpf_vm *vm, bpftime_error_print fn)
{
	if (vm && vm->ops->set_error_print)
		vm->ops->set_error_print(vm, fn);
}

int ebpf_register(struct ebpf_vm *vm, unsigned index, const char *name,
		  void *fn)
{
	return vm && name ? vm->ops->register_helper(vm, index, name, fn) : -1;
}

int ebpf_register_data_bounds_check(struct ebpf_vm *vm, bpftime_bounds_check fn,
				    void *ctx)
{
	return vm && vm->ops->register_bounds ?
		       vm->ops->register_bounds(vm, fn, ctx) :
		       -1;
}

static void report_error(char **out, char *error)
{
	if (out)
		*out = error;
	else
		free(error);
}

int ebpf_load(struct ebpf_vm *vm, const void *code, uint32_t len, char **errmsg)
{
	char *error = NULL;
	int rc = vm ? vm->ops->load(vm, code, len, &error) : -1;
	if (rc < 0)
		report_error(errmsg,
			     vm ? error : strdup("VM instance is null"));
	return rc;
}

void ebpf_unload_code(struct ebpf_vm *vm)
{
	if (vm)
		vm->ops->unload(vm);
}

int ebpf_exec(const struct ebpf_vm *vm, void *mem, size_t len, uint64_t *result)
{
	return vm && result ? vm->ops->exec(vm, mem, len, result) : -1;
}

ebpf_jit_fn ebpf_compile(struct ebpf_vm *vm, char **errmsg)
{
	char *error = NULL;
	ebpf_jit_fn fn = vm ? vm->ops->compile(vm, &error) : NULL;
	if (!fn)
		report_error(errmsg,
			     vm ? error : strdup("VM instance is null"));
	return fn;
}

void ebpf_set_lddw_helpers(struct ebpf_vm *vm, bpftime_resolver fd,
			   bpftime_resolver idx, uint64_t (*value)(uint64_t),
			   bpftime_resolver var, bpftime_resolver code)
{
	if (vm)
		vm->ops->set_lddw(vm, (struct bpftime_lddw_helpers){
					      fd, idx, value, var, code });
}

int ebpf_set_unwind_function_index(struct ebpf_vm *vm, unsigned idx)
{
	return vm && vm->ops->set_unwind ? vm->ops->set_unwind(vm, idx) : -1;
}

int ebpf_set_pointer_secret(struct ebpf_vm *vm, uint64_t secret)
{
	return vm && vm->ops->set_secret ? vm->ops->set_secret(vm, secret) : -1;
}

ebpf_jit_fn ebpf_load_aot_object(struct ebpf_vm *vm, const void *buf,
				 size_t len)
{
	return vm && vm->ops->load_aot && buf ?
		       vm->ops->load_aot(vm, buf, len) :
		       NULL;
}
