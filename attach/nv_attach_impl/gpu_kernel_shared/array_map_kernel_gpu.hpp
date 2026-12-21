/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_KERNEL_GPU_MAP_HPP
#define _BPFTIME_KERNEL_GPU_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include "cuda.h"

namespace bpftime
{

// implementation of array map
class array_map_kernel_gpu_impl {
	size_t value_data_offset;
	uint8_t *value_data()
	{
		return reinterpret_cast<uint8_t *>(this) + value_data_offset;
	}
	uint32_t _value_size;
	uint32_t _max_entries;
	uint32_t slot;
	uint32_t kernel_map_id;
	bool has_kernel_map = false;
	uint64_t cache_token = local_gpu_devptr_cache::next_token();

	int init_map_fd();

    public:
	const static bool should_lock = false;
	array_map_kernel_gpu_impl(uint8_t *buf, uint32_t slot, uint32_t km_id,
				  uint32_t value_size, uint32_t max_entries);
	~array_map_kernel_gpu_impl();
	void release_local_view() const;

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	void *get_raw_data() const;

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};

} // namespace bpftime

#endif // _BPFTIME_ARRAY_MAP_HPP
