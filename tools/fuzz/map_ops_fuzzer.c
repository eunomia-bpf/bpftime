// SPDX-License-Identifier: MIT
// Copyright (c) 2026, eunomia-bpf org
#include "bpftime_test.h"
#include <linux/bpf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static char name[64];
static size_t last_value_buffer_size;

static void cleanup(void)
{
	bpftime_destroy_global_shm();
	bpftime_rs_shm_remove(name);
}

size_t bpftime_map_ops_fuzzer_last_value_buffer_size(void)
{
	return last_value_buffer_size;
}

struct input {
	const uint8_t *data;
	size_t left;
};

static uint8_t byte(struct input *in)
{
	if (!in->left)
		return 0;
	in->left--;
	return *in->data++;
}

static void fill(struct input *in, uint8_t *dst, size_t len)
{
	size_t n = len < in->left ? len : in->left;
	if (n) {
		memcpy(dst, in->data, n);
		in->data += n;
		in->left -= n;
	}
	memset(dst + n, 0, len - n);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size)
{
	static const int types[] = {
		BPF_MAP_TYPE_HASH, BPF_MAP_TYPE_ARRAY, BPF_MAP_TYPE_PERCPU_HASH,
		BPF_MAP_TYPE_PERCPU_ARRAY, BPF_MAP_TYPE_LRU_HASH,
		BPF_MAP_TYPE_QUEUE, BPF_MAP_TYPE_STACK,
	};
	static const uint32_t flags[] = { 0, BPF_F_RDONLY, BPF_F_WRONLY };
	if (!name[0]) {
		snprintf(name, sizeof(name), "bpftime_map_ops_fuzz_%d", getpid());
		bpftime_rs_shm_remove(name);
		setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1);
		bpftime_initialize_global_shm(SHM_CREATE_ONLY);
		atexit(cleanup);
	}

	struct input in = { data, size };
	const int type = types[byte(&in) % 7];
	const bool array = type == BPF_MAP_TYPE_ARRAY || type == BPF_MAP_TYPE_PERCPU_ARRAY;
	const bool keyless = type == BPF_MAP_TYPE_QUEUE || type == BPF_MAP_TYPE_STACK;
	uint32_t key_size = 1 + byte(&in) % 64;
	if (array || keyless)
		key_size = array ? sizeof(uint32_t) : 0;
	bpftime_map_attr attr = { .type = type, .key_size = key_size };
	attr.value_size = 1 + byte(&in);
	attr.max_ents = 1 + byte(&in) % 64;
	attr.flags = flags[byte(&in) % 3];
	const int fd = 1;
	last_value_buffer_size = 0;
	if (bpftime_maps_create(fd, "fuzz_map", attr) != fd)
		return 0;

	// Syscall updates on per-CPU maps include all slots.
	size_t width = bpftime_map_value_size_from_syscall(fd);
	if (width < attr.value_size)
		width = attr.value_size;
	uint8_t key[64], next[64];
	uint8_t *value = calloc(1, width);
	if (value)
		last_value_buffer_size = width;
	for (int i = 0; value && in.left && i < 256; i++) {
		uint8_t op = byte(&in);
		bool sys = op & 0x80;
		uint64_t update = (op >> 4) & 3;
		if (keyless) {
			// Push, peek, pop, lookup and delete.
			static const int ops[] = { 5, 7, 6, 3 };
			int action = ops[op & 3];
			if (action == 5)
				fill(&in, value, width);
			bpftime_map_apply(fd, action, NULL, value,
					  action == 5 ? update : 0, sys);
			continue;
		}
		fill(&in, key, key_size);
		switch (op & 7) {
		case 0:
			fill(&in, value, width);
			bpftime_map_update_elem_with_origin(fd, key, value, update, sys);
			break;
		case 1: {
			const void *found = bpftime_map_lookup_elem_with_origin(fd, key, sys);
			if (found)
				memcpy(value, found, attr.value_size);
			break;
		}
		case 2:
			bpftime_map_delete_elem_with_origin(fd, key, sys);
			break;
		case 3:
		case 4:
			bpftime_map_apply(fd, 4, (op & 7) == 3 ? key : NULL, next, 0, sys);
			break;
		case 5:
			if (!array)
				bpftime_map_apply(fd, 3, key, value, 0, sys);
			break;
		}
	}
	free(value);
	bpftime_close(fd);
	return 0;
}
