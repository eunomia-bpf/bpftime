/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _PERF_EVENT_ARRAY_HPP
#define _PERF_EVENT_ARRAY_HPP
#include <cstdint>
#include "bpftime_flat_shm.hpp"

namespace bpftime
{

using i32_vec = shm_vector<int32_t>;
class perf_event_array_map_impl {
    private:
	i32_vec data;

    public:
	const static bool should_lock = false;
	perf_event_array_map_impl(managed_shared_memory &memory,
			      uint32_t key_size, uint32_t value_size,
			      uint32_t max_entries);

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);
};
} // namespace bpftime
#endif
