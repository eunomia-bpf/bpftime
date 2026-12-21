// SPDX-License-Identifier: MIT
#pragma once
#include <stddef.h>
struct ebpf_inst;

#ifdef __cplusplus
namespace bpftime {
extern "C" {
#endif
struct bpftime_object;
struct bpftime_object_program_view {
	const char *name;
	const struct ebpf_inst *insns;
	size_t count;
};
struct bpftime_object *bpftime_object_open(const char *path);
void bpftime_object_close(struct bpftime_object *obj);
// NULL name selects the first program. The view expires at close.
struct bpftime_object_program_view bpftime_object_program(
	struct bpftime_object *obj, const char *name);
#ifdef __cplusplus
}
}
#endif
