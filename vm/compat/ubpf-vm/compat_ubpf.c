#define _POSIX_C_SOURCE 200809L
#include "bpftime_vm_compat.h"
#include <errno.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <ubpf.h>

struct ubpf_backend {
	struct ebpf_vm base;
	struct ubpf_vm *vm;
	struct bpftime_lddw_helpers lddw;
	// Slot zero stays unused. Each other slot records the original helper
	// ID.
	unsigned ids[UBPF_MAX_EXT_FUNCS];
	unsigned count;
};

static struct ubpf_vm *backend(const struct ebpf_vm *vm)
{
	return ((const struct ubpf_backend *)vm)->vm;
}

// Keep interpreter faults off the host process's stderr by default.
static int silent_error(FILE *stream, const char *fmt, ...)
{
	(void)stream;
	(void)fmt;
	return 0;
}

static struct ebpf_vm *create_ubpf_vm_instance(void)
{
	struct ubpf_backend *b = calloc(1, sizeof(*b));
	if (!b)
		return NULL;
	b->vm = ubpf_create();
	if (!b->vm) {
		free(b);
		return NULL;
	}
	ubpf_set_error_print(b->vm, silent_error);
	ubpf_set_instruction_limit(b->vm, 1000000, NULL);
	return &b->base;
}

static void destroy(struct ebpf_vm *vm)
{
	ubpf_destroy(backend(vm));
	free(vm);
}

static int register_helper(struct ebpf_vm *vm, unsigned id, const char *name,
			   void *fn)
{
	struct ubpf_backend *b = (struct ubpf_backend *)vm;
	unsigned slot = b->count + 1;
	if (slot >= UBPF_MAX_EXT_FUNCS)
		return -1;
	int rc = ubpf_register(b->vm, slot, name, as_external_function_t(fn));
	if (rc)
		return rc;
	b->ids[slot] = id;
	b->count = slot;
	return !strcmp(name, "bpf_tail_call") ?
		       ubpf_set_unwind_function_index(b->vm, slot) :
		       0;
}

static int patch_error(char **error, const char *fmt, ...)
{
	char message[128];
	va_list args;
	va_start(args, fmt);
	vsnprintf(message, sizeof(message), fmt, args);
	va_end(args);
	*error = strdup(message);
	return -EINVAL;
}

static int patch_lddw(const struct bpftime_lddw_helpers *h,
		      struct ebpf_inst *insn, size_t pc, char **error)
{
	unsigned src = insn->src_reg;
	if (!src)
		return 0;
	const bpftime_resolver resolve[] = { NULL,	   h->map_by_fd,
					     h->map_by_fd, h->var_addr,
					     h->code_addr, h->map_by_idx,
					     h->map_by_idx };
	if (src >= sizeof(resolve) / sizeof(*resolve))
		return patch_error(
			error,
			"Unable to patch lddw instruction at %zu, unsupported src_reg %u",
			pc, src);
	bool value = src == 2 || src == 6;
	if (!resolve[src] || (value && !h->map_val)) {
		static const char *const names[] = { NULL,
						     "map_by_fd",
						     "map_by_fd or map_val",
						     "var_addr",
						     "code_addr",
						     "map_by_idx",
						     "map_by_idx or map_val" };
		return patch_error(
			error,
			"Unable to patch lddw instruction at %zu, %s not defined",
			pc, names[src]);
	}
	uint64_t imm = resolve[src](insn->imm);
	if (value)
		imm = h->map_val(imm) + insn[1].imm;
	insn->imm = (uint32_t)imm;
	insn[1].imm = imm >> 32;
	insn->src_reg = 0;
	return 0;
}

static int patch_code(const struct ubpf_backend *b, struct ebpf_inst *code,
		      size_t count, char **error)
{
	for (size_t i = 0; i < count; i++) {
		struct ebpf_inst *insn = &code[i];
		if (insn->code == EBPF_OP_LDDW) {
			if (i + 1 == count)
				return patch_error(
					error,
					"Unable to patch lddw instructions at %zu, it's the last instruction",
					i);
			int rc = patch_lddw(&b->lddw, insn, i, error);
			if (rc)
				return rc;
			i++;
		} else if (insn->code == EBPF_OP_CALL && !insn->src_reg) {
			// Local calls use relative offsets. Only static calls
			// have IDs.
			unsigned slot = b->count;
			while (slot && b->ids[slot] != (unsigned)insn->imm)
				slot--;
			if (!slot) {
				if (insn->imm >= UBPF_MAX_EXT_FUNCS)
					return patch_error(
						error,
						"invalid call immediate at PC %zu",
						i);
				return patch_error(
					error,
					"call to nonexistent function %d at PC %zu",
					insn->imm, i);
			}
			insn->imm = slot;
		}
	}
	return 0;
}

static int load(struct ebpf_vm *vm, const void *code, uint32_t len,
		char **error)
{
	if (len % sizeof(struct ebpf_inst)) {
		*error = strdup("Length of code must be a multiple of 8");
		return -1;
	}
	if (!code || !len)
		return patch_error(error, "Empty program");
	struct ebpf_inst *copy = malloc(len);
	if (!copy)
		return -ENOMEM;
	memcpy(copy, code, len);
	struct ubpf_backend *b = (struct ubpf_backend *)vm;
	int rc = patch_code(b, copy, len / sizeof(*copy), error);
	if (!rc)
		rc = ubpf_load(b->vm, copy, len, error);
	free(copy);
	return rc;
}

static ebpf_jit_fn compile(struct ebpf_vm *vm, char **error)
{
	struct ubpf_vm *u = backend(vm);
	// A short output buffer leaves the loaded bytecode intact for retry.
	for (size_t size = 64 * 1024;; size *= 2) {
		ubpf_set_jit_code_size(u, size);
		ebpf_jit_fn fn = ubpf_compile(u, error);
		if (fn || !*error || size >= 4 * 1024 * 1024 ||
		    strcmp(*error, "Target buffer too small"))
			return fn;
		free(*error);
		*error = NULL;
	}
}

static void unload(struct ebpf_vm *vm)
{
	ubpf_unload_code(backend(vm));
}

static int exec(const struct ebpf_vm *vm, void *mem, size_t len,
		uint64_t *result)
{
	return ubpf_exec(backend(vm), mem, len, result);
}

static void set_lddw(struct ebpf_vm *vm, struct bpftime_lddw_helpers helpers)
{
	((struct ubpf_backend *)vm)->lddw = helpers;
}

static bool toggle_bounds(struct ebpf_vm *vm, bool enable)
{
	return ubpf_toggle_bounds_check(backend(vm), enable);
}

static void set_error_print(struct ebpf_vm *vm, bpftime_error_print fn)
{
	ubpf_set_error_print(backend(vm), fn);
}

static int register_bounds(struct ebpf_vm *vm, bpftime_bounds_check fn,
			   void *ctx)
{
	return ubpf_register_data_bounds_check(backend(vm), ctx, fn);
}

static int set_unwind(struct ebpf_vm *vm, unsigned idx)
{
	return ubpf_set_unwind_function_index(backend(vm), idx);
}

static int set_secret(struct ebpf_vm *vm, uint64_t secret)
{
	return ubpf_set_pointer_secret(backend(vm), secret);
}

__attribute__((constructor)) static void register_ubpf_vm_factory(void)
{
	static const struct bpftime_vm_ops ops = {
		.name = "ubpf",
		.create = create_ubpf_vm_instance,
		.destroy = destroy,
		.register_helper = register_helper,
		.load = load,
		.unload = unload,
		.exec = exec,
		.compile = compile,
		.set_lddw = set_lddw,
		.toggle_bounds = toggle_bounds,
		.set_error_print = set_error_print,
		.register_bounds = register_bounds,
		.set_unwind = set_unwind,
		.set_secret = set_secret,
	};
	bpftime_register_vm_factory(&ops);
}
