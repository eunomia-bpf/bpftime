/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _PROG_ARRAY_HPP
#define _PROG_ARRAY_HPP
#include <cstdint>
#include "bpftime_flat_shm.hpp"

namespace bpftime
{

using i32_vec = shm_vector<int32_t>;
class prog_array_map_impl {
    private:
	// Kernel programs are stored by id; bpftime programs use encoded fake
	// fds because their handlers live in bpftime shared memory.
	i32_vec data;

    public:
	const static bool should_lock = false;
	prog_array_map_impl(managed_shared_memory &memory,
			    uint32_t key_size, uint32_t value_size,
			    uint32_t max_entries);

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	const i32_vec &entries() const noexcept { return data; }
	static constexpr int32_t INVALID_ENTRY = -1;
	static constexpr bool is_userspace_prog_fd_entry(int32_t v) noexcept
	{
		return v < INVALID_ENTRY;
	}
	static constexpr int decode_userspace_prog_fd(int32_t v) noexcept
	{
		return -v - 2;
	}
};
} // namespace bpftime
#endif
