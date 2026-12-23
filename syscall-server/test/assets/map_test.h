// SPDX-License-Identifier: MIT
#pragma once
#include <linux/bpf.h>
#include <stdint.h>

// The preload test calls libc. The seccomp test issues the instruction directly.
static inline int map_create(int type, unsigned key_size, unsigned value_size,
			     unsigned max_entries, unsigned flags)
{
	union bpf_attr attr = {
		.map_type = type, .key_size = key_size, .value_size = value_size,
		.max_entries = max_entries, .map_flags = flags,
	};
	return bpf_call(BPF_MAP_CREATE, &attr);
}

static inline int map_element(int cmd, int fd, const void *key, const void *value,
			      uint64_t flags)
{
	union bpf_attr attr = {
		.map_fd = fd, .key = (uintptr_t)key,
		.value = (uintptr_t)value, .flags = flags,
	};
	return bpf_call(cmd, &attr);
}

static inline int map_update(int fd, const void *key, const void *value, uint64_t flags)
{
	return map_element(BPF_MAP_UPDATE_ELEM, fd, key, value, flags);
}

#define map_lookup(fd, key, out) map_element(BPF_MAP_LOOKUP_ELEM, fd, key, out, 0)
#define map_lookup_and_delete(fd, key, out) \
	map_element(BPF_MAP_LOOKUP_AND_DELETE_ELEM, fd, key, out, 0)
#define map_get_next_key(fd, key, out) map_element(BPF_MAP_GET_NEXT_KEY, fd, key, out, 0)
