#ifndef _NV_GPU_RINGBUF_MAP_HPP
#define _NV_GPU_RINGBUF_MAP_HPP

#include "bpf_map/map_common_def.hpp"
#include "cuda.h"
#include <cstddef>
#include <functional>
#include <utility>
namespace bpftime
{

struct ringbuf_header {
	uint64_t head;
	uint64_t tail;
	int dirty;
};

class nv_gpu_ringbuf_map_impl {
	/**
	    Memory layout of each thread:
	    |struct ringbuf_header|(uint64_t)size of data in page 0|page0 (in
	   size of value size)|(uint64_t) size of data in page 1|page1 (in size
	   of value size)|.........
	    */

	// CUdeviceptr server_gpu_memory;
	size_t data_buffer_offset;
	uint8_t *data_buffer()
	{
		return reinterpret_cast<uint8_t *>(this) + data_buffer_offset;
	}
	uint64_t value_size;
	uint64_t max_entries;
	uint64_t thread_count;

	uint64_t entry_size;
	uint64_t cache_token = local_gpu_devptr_cache::next_token();

    public:
	const static bool should_lock = true;
	nv_gpu_ringbuf_map_impl(uint8_t *buf, uint64_t value_size,
				uint64_t max_entries, uint64_t thread_count);

	void *elem_lookup(const void *key, int *err_out = nullptr);

	long elem_update(const void *key, const void *value, uint64_t flags);

	long elem_delete(const void *key);

	int map_get_next_key(const void *key, void *next_key);
	// Only to be called at syscall server side
	int
	drain_data(const std::function<void(const void *, uint64_t size)> &fn);

	CUdeviceptr get_gpu_mem_buffer()
	{
		return try_initialize_for_agent_and_get_mapped_address();
	}
	uint64_t get_max_thread_count() const
	{
		return thread_count;
	}
	~nv_gpu_ringbuf_map_impl();

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};
} // namespace bpftime

#endif
