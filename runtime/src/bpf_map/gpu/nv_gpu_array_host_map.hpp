#ifndef _NV_GPU_ARRAY_HOST_MAP_HPP
#define _NV_GPU_ARRAY_HOST_MAP_HPP

#include "bpf_map/map_common_def.hpp"
#include "cuda.h"
#include "handler/handler_manager.hpp"
#include <cstdint>

namespace bpftime
{

// GPU per-thread array map using boost::interprocess + cudaHostRegister
// This is for platforms that don't support CUDA IPC (e.g., Tegra)
class nv_gpu_array_host_map_impl {
	// Data buffer in boost::interprocess shared memory
	// Layout: char BUF[MAX_ENTRIES][THREAD_COUNT][VALUE_SIZE]
	bytes_vec data_buffer;

	uint64_t value_size;
	uint64_t max_entries;
	uint64_t thread_count;
	uint64_t entry_size; // thread_count * value_size
	uint64_t cache_token = local_gpu_devptr_cache::next_token();

    public:
	const static bool should_lock = true;
	nv_gpu_array_host_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint64_t value_size, uint64_t max_entries,
		uint64_t thread_count);

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);

	CUdeviceptr get_gpu_mem_buffer()
	{
		return try_initialize_for_agent_and_get_mapped_address();
	}
	uint64_t get_max_thread_count() const
	{
		return thread_count;
	}
	~nv_gpu_array_host_map_impl();

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};
} // namespace bpftime

#endif
