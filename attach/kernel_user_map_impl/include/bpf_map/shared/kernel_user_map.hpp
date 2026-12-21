/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_USER_MAP_HPP
#define _BPFTIME_KERNEL_USER_MAP_HPP
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <bpf_map/map_common_def.hpp>
namespace bpftime
{

enum class bpf_map_type : int;

// Generic kernel-user map for KERNEL_USER_ARRAY, KERNEL_USER_PERCPU_ARRAY
// and KERNEL_USER_HASH. Array maps keep the BPF_F_MMAPABLE
// roundup(value_size, 8) element-stride mmap fast path; per-cpu and hash
// maps forward to the kernel map fd. Process-local fds/mmap pointers live in
// .bss slot tables, never in shared memory.
class kernel_user_map_impl {
	bpf_map_type map_type;
	size_t bytes=0;
 uint8_t *data(){return reinterpret_cast<uint8_t *>(this+1);}
	uint32_t value_size = 0;
	uint32_t max_entries = 0;
	int kernel_map_id = -1;
	int ncpu = 1;
	uint32_t local_slot_;

	// Resolved target of an array write: a mapped element, the kernel
	// fd for the syscall fallback, or a negative errno.
	struct array_target {
		uint8_t *elem = nullptr;
		int fd = -1;
		uint32_t elem_size = 0;
		long err = 0;
	};
	uint8_t *local_array_ptr(const void *key) noexcept;
	array_target resolve_array_target(const void *key);

    public:
	const static bool should_lock = false;
	kernel_user_map_impl(uint32_t local_slot, bpf_map_type type,
			     int km_id, uint32_t value_size,
			     uint32_t max_entries);
	~kernel_user_map_impl();

	void *elem_lookup(const void *key);
	long elem_update(const void *key, const void *value, uint64_t flags);
	long elem_delete(const void *key);
	int map_get_next_key(const void *key, void *next_key);
};

} // namespace bpftime

#endif // _BPFTIME_KERNEL_USER_MAP_HPP
