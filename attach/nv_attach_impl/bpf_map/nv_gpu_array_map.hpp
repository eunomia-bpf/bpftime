#ifndef _NV_GPU_ARRAY_MAP_HPP
#define _NV_GPU_ARRAY_MAP_HPP

#include "bpf_map/map_common_def.hpp"
#include "bpf_map/local_gpu_devptr_cache.hpp"
#include "cuda.h"
#include "handler/handler_manager.hpp"
#include <cstdint>

namespace bpftime
{

// Mapping strategy for the cuMemAlloc device buffer.
enum class nv_gpu_array_mode {
	// BPF_MAP_TYPE_GPU_ARRAY_MAP: the agent opens the IPC handle on a
	// probed context and copies through a private non-blocking stream;
	// entries hold a single value.
	shared,
	// BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP: entries are laid out as
	// [entry][thread] and copied synchronously on the current context.
	per_thread,
};

// GPU array map whose buffer lives in device memory (cuMemAlloc) and is
// shared across processes through a CUDA IPC handle. One implementation
// covers both the shared and the per-GPU-thread layouts.
class nv_gpu_device_array_map_impl {
	// char BUF[MAX_ENTRIES][THREAD_COUNT][VALUE_SIZE]
	CUipcMemHandle gpu_mem_handle;
	CUdeviceptr server_gpu_shared_mem;
	// Shared mode only: the context owning the buffer on the server side
	// and the context/private stream used by an agent.
	CUcontext owner_cuda_context;
	CUcontext agent_cuda_context;
	CUstream agent_stream;
	uint64_t max_entries;
	uint64_t thread_count;
	uint64_t entry_size; // thread_count * value_size
	nv_gpu_array_mode mode;
	uint64_t cache_token = local_gpu_devptr_cache::next_token();

	// Host-side staging buffer for one entry
	bytes_vec value_buffer;

    public:
	const static bool should_lock = true;
	nv_gpu_device_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint64_t value_size, uint64_t max_entries,
		nv_gpu_array_mode mode, uint64_t thread_count = 1);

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
	~nv_gpu_device_array_map_impl();

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};

// GPU array map backed by boost::interprocess shared memory and exposed to
// the GPU through cuMemHostGetDevicePointer. Covers both the plain shared
// layout (thread_count == 1) and the per-GPU-thread layout (thread_count >
// 1), for platforms without CUDA IPC.
class nv_gpu_host_array_map_impl {
	// Layout: char BUF[MAX_ENTRIES][THREAD_COUNT][VALUE_SIZE]
	bytes_vec data_buffer;

	uint64_t max_entries;
	uint64_t thread_count;
	uint64_t entry_size; // thread_count * value_size
	uint64_t cache_token = local_gpu_devptr_cache::next_token();

    public:
	const static bool should_lock = true;
	nv_gpu_host_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint64_t value_size, uint64_t max_entries,
		uint64_t thread_count = 1);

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

	CUdeviceptr try_initialize_for_agent_and_get_mapped_address();
};
} // namespace bpftime

#endif
