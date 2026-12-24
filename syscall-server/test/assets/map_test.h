// SPDX-License-Identifier: MIT
#pragma once
#include "preload_test.h"

// Extra create fields are needed only for maps with an inner template.
#define map_create(type, ks, vs, count, options, ...) \
	bpf_call(BPF_MAP_CREATE, &(union bpf_attr){ \
		.map_type = (type), .key_size = (ks), .value_size = (vs), \
		.max_entries = (count), .map_flags = (options), __VA_ARGS__ })

#define u64_array(count) map_create(BPF_MAP_TYPE_ARRAY, 4, 8, count, 0)

#define map_element(cmd, fd, k, v, options) \
	bpf_call(cmd, &(union bpf_attr){ .map_fd = (fd), .key = (uintptr_t)(k), \
		.value = (uintptr_t)(v), .flags = (options) })

#define map_update(fd, key, value, flags) \
	map_element(BPF_MAP_UPDATE_ELEM, fd, key, value, flags)
#define map_lookup(fd, key, out) map_element(BPF_MAP_LOOKUP_ELEM, fd, key, out, 0)
#define map_lookup_and_delete(fd, key, out) \
	map_element(BPF_MAP_LOOKUP_AND_DELETE_ELEM, fd, key, out, 0)
#define map_get_next_key(fd, key, out) map_element(BPF_MAP_GET_NEXT_KEY, fd, key, out, 0)
