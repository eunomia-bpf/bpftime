#ifndef _NV_GPU_SHARED_HASH_MAP_HPP
#define _NV_GPU_SHARED_HASH_MAP_HPP

#include "bpf_map/map_common_def.hpp"
#include "bpf_map/nv_gpu_array_map.hpp"
#include "cuda.h"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <cstdint>

namespace bpftime
{

// Similar to the standalone `hash_table` with open addressing and linear probing,
// For simplicity, we store the key and value separately.
class nv_gpu_shared_hash_map_impl {
	// the underlying array map to store the value
	nv_gpu_device_array_map_impl array_map;
	uint64_t _key_size;
	uint64_t _num_buckets;
	size_t _count; // Current number of elements

	// Host-side buffer for all of keys
	size_t key_buffer_offset;
	uint8_t *key_buffer()
	{
		return reinterpret_cast<uint8_t *>(this) + key_buffer_offset;
	}

	inline size_t get_elem_offset(size_t index) const
	{
		return index * (4 + _key_size);
	}

	// The four-byte occupancy field can be unaligned for odd key sizes.
	inline bool is_empty(size_t index)
	{
		return key_buffer()[get_elem_offset(index)] == 0;
	}

	inline void set_empty(size_t index)
	{
		key_buffer()[get_elem_offset(index)] = 0;
	}

	inline void set_filled(size_t index)
	{
		key_buffer()[get_elem_offset(index)] = 1;
	}

	inline void *get_key(size_t index)
	{
		return key_buffer() + get_elem_offset(index) + 4;
	}

	inline size_t get_index_of_key(const void *key)
	{
		auto *keys = key_buffer();
		if (key == nullptr || key < keys ||
		    key >= keys + get_elem_offset(_num_buckets))
			return -1;
		return (static_cast<const uint8_t *>(key) - keys) /
		       (4 + _key_size);
	}

	void *key_lookup(const void *key);

    public:
	// Delegated to bpf_map_handler::map_lock like all container maps.
	const static bool should_lock = true;

	nv_gpu_shared_hash_map_impl(uint8_t *buf, uint32_t slot,
				    uint64_t max_entries, uint64_t key_size,
				    uint64_t value_size);

	void *elem_lookup(const void *key);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	CUdeviceptr get_gpu_mem_buffer()
	{
		return try_initialize_for_agent_and_get_mapped_address();
	}
	uint64_t get_max_thread_count() const
	{
		return 1;
	}
	void release_local_view() const
	{
		array_map.release_local_view();
	}
	~nv_gpu_shared_hash_map_impl();

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};
} // namespace bpftime

#endif
