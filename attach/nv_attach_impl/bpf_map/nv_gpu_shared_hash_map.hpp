#ifndef _NV_GPU_SHARED_HASH_MAP_HPP
#define _NV_GPU_SHARED_HASH_MAP_HPP

#include "bpf_map/map_common_def.hpp"
#include "bpf_map/nv_gpu_array_map.hpp"
#include "cuda.h"
#include "handler/handler_manager.hpp"
#include <cstdint>

namespace bpftime
{

// Similar to the standalone `hash_table` with open addressing and linear
// probing, For simplicity, we store the key and value separately.
class nv_gpu_shared_hash_map_impl {
	// the underlying array map to store the value
	nv_gpu_device_array_map_impl array_map;
	uint64_t _key_size;
	uint64_t _num_buckets;

	// One byte publishes the key after its device value is installed.
	bytes_vec key_buffer;
	uint8_t *bucket(size_t i)
	{
		return key_buffer.data() + i * (_key_size + 1);
	}
	bool occupied(size_t i)
	{
		return i < _num_buckets &&
		       __atomic_load_n(bucket(i), __ATOMIC_ACQUIRE);
	}
	size_t probe(const void *key);

    public:
	// Delegated to bpf_map_handler::map_lock like all container maps.
	const static bool should_lock = true;

	nv_gpu_shared_hash_map_impl(bpftime::managed_shared_memory &memory,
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
	~nv_gpu_shared_hash_map_impl();

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};
} // namespace bpftime

#endif
