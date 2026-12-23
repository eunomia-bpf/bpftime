// SPDX-License-Identifier: MIT
#pragma once
#include <linux/bpf.h>
#include <stdint.h>

// The preload test calls libc. The seccomp test issues the instruction directly.
static int bpf_call(int cmd, union bpf_attr *attr);

static int map_create(int type, unsigned key_size, unsigned value_size,
		      unsigned max_entries, unsigned flags)
{
	union bpf_attr attr = { 0 };
	attr.map_type = type;
	attr.key_size = key_size;
	attr.value_size = value_size;
	attr.max_entries = max_entries;
	attr.map_flags = flags;
	return bpf_call(BPF_MAP_CREATE, &attr);
}

static int map_element(int cmd, int fd, const void *key, const void *value,
		       uint64_t flags)
{
	union bpf_attr attr = { 0 };
	attr.map_fd = fd;
	attr.key = (uintptr_t)key;
	attr.value = (uintptr_t)value;
	attr.flags = flags;
	return bpf_call(cmd, &attr);
}

static int map_update(int fd, const void *key, const void *value, uint64_t flags)
{
	return map_element(BPF_MAP_UPDATE_ELEM, fd, key, value, flags);
}

static int map_lookup(int fd, const void *key, void *value)
{
	return map_element(BPF_MAP_LOOKUP_ELEM, fd, key, value, 0);
}
