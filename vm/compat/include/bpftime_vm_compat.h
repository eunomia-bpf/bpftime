#ifndef BPFTIME_VM_COMPAT_H
#define BPFTIME_VM_COMPAT_H

#include "ebpf-vm.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int (*bpftime_error_print)(FILE *, const char *, ...);
typedef bool (*bpftime_bounds_check)(void *, uint64_t, uint64_t);
typedef uint64_t (*bpftime_resolver)(uint32_t);

struct bpftime_lddw_helpers {
	bpftime_resolver map_by_fd, map_by_idx;
	uint64_t (*map_val)(uint64_t);
	bpftime_resolver var_addr, code_addr;
};

struct ebpf_vm {
	const struct bpftime_vm_ops *ops;
};

// Backends embed ebpf_vm and own the enclosing allocation. Load and
// compile receive a writable error slot and return caller-owned messages.
struct bpftime_vm_ops {
	const char *name;
	struct ebpf_vm *(*create)(void);
	void (*destroy)(struct ebpf_vm *);
	int (*register_helper)(struct ebpf_vm *, unsigned, const char *,
			       void *);
	int (*load)(struct ebpf_vm *, const void *, uint32_t, char **);
	void (*unload)(struct ebpf_vm *);
	int (*exec)(const struct ebpf_vm *, void *, size_t, uint64_t *);
	ebpf_jit_fn (*compile)(struct ebpf_vm *, char **);
	void (*set_lddw)(struct ebpf_vm *, struct bpftime_lddw_helpers);

	// Optional operations.
	ebpf_jit_fn (*load_aot)(struct ebpf_vm *, const void *, size_t);
	bool (*toggle_bounds)(struct ebpf_vm *, bool);
	void (*set_error_print)(struct ebpf_vm *, bpftime_error_print);
	int (*register_bounds)(struct ebpf_vm *, bpftime_bounds_check, void *);
	int (*set_unwind)(struct ebpf_vm *, unsigned);
	int (*set_secret)(struct ebpf_vm *, uint64_t);
};

// Register static tables at startup, before creating any VMs.
int bpftime_register_vm_factory(const struct bpftime_vm_ops *ops);

#ifdef __cplusplus
}
#endif
#endif
