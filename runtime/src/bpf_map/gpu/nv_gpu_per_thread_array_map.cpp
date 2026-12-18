#include "nv_gpu_per_thread_array_map.hpp"
#include "bpftime_internal.h"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "nv_gpu_gdrcopy.hpp"
#include "cuda.h"
#include "linux/bpf.h"
#include "spdlog/spdlog.h"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <unistd.h>

using namespace bpftime;
CUdeviceptr
nv_gpu_per_thread_array_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	if (server_gpu_shared_mem == 0)
		return 0;
	if (shm_holder.global_shared_memory.get_open_type() !=
	    shm_open_type::SHM_OPEN_ONLY) {
		return server_gpu_shared_mem;
	}
	return static_cast<CUdeviceptr>(
		g_local_gpu_devptr_cache.get_or_init(cache_token, [&]() {
			SPDLOG_INFO(
				"Initializing nv_gpu_array_map_impl at pid {}",
				getpid());
			CUdeviceptr ptr = 0;
			if (auto err = cuIpcOpenMemHandle(
				    &ptr, gpu_mem_handle,
				    CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
			    err != CUDA_SUCCESS) {
				SPDLOG_ERROR(
					"Unable to map CUDA IPC memory, error={}",
					(int)err);
				return (CUdeviceptr)0;
			}
			SPDLOG_INFO("Mapped GPU memory for gpu array map: {}",
				    ptr);
			return ptr;
		}));
}
nv_gpu_per_thread_array_map_impl::nv_gpu_per_thread_array_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint64_t value_size,
	uint64_t max_entries, uint64_t thread_count)
	: gpu_mem_handle{}, server_gpu_shared_mem(0), value_size(value_size),
	  max_entries(max_entries), thread_count(thread_count),
	  entry_size(thread_count * value_size),
	  value_buffer(memory.get_segment_manager())
{
	value_buffer.resize(entry_size);
	auto total_buffer_size =
		(uint64_t)value_size * max_entries * thread_count;
	SPDLOG_INFO(
		"Initializing map type of BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP, total_buffer_size={}",
		total_buffer_size);
	if (auto err = cuMemAlloc(&server_gpu_shared_mem, total_buffer_size);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to allocate GPU buffer for nv_gpu_array_map_impl: {}",
			(int)err);
		server_gpu_shared_mem = 0;
		return;
	}
	if (auto err = cuMemsetD8(server_gpu_shared_mem, 0, total_buffer_size);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR("Unable to fill GPU buffer with zero: {}",
			     (int)err);
	}
	if (auto err = cuIpcGetMemHandle(&this->gpu_mem_handle,
					 server_gpu_shared_mem);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to open CUDA IPC handle for nv_gpu_array_map_impl: {}",
			(int)err);
		cuMemFree(server_gpu_shared_mem);
		server_gpu_shared_mem = 0;
		return;
	}
}

void *nv_gpu_per_thread_array_map_impl::elem_lookup(const void *key,
						    int *err_out)
{
	auto key_val = *(uint32_t *)key;
	if (key_val >= max_entries) {
		if (err_out)
			*err_out = -ENOENT;
		return nullptr;
	}
	auto base = try_initialize_for_agent_and_get_mapped_address();
	if (base == 0) {
		if (err_out)
			*err_out = server_gpu_shared_mem == 0 ? -ENOMEM :
								-EINVAL;
		return nullptr;
	}
	auto total_buffer_size =
		(uint64_t)entry_size * max_entries;
	auto copy_offset_bytes = (uint64_t)key_val * entry_size;
	if (bpftime::gpu::gdrcopy::copy_from_device_to_host_with_gdrcopy(
		    this, "BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP", base,
		    total_buffer_size, copy_offset_bytes, value_buffer.data(),
		    entry_size, entry_size)) {
		return value_buffer.data();
	}

	if (CUresult err = cuMemcpyDtoH(value_buffer.data(),
					(CUdeviceptr)base +
						key_val * entry_size,
					entry_size);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR("Unable to copy bytes from GPU to host: {}",
			     (int)err);
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	// Memory barrier: ensure GPU data is visible to CPU
	std::atomic_thread_fence(std::memory_order_acquire);
	SPDLOG_DEBUG("Copied GPU memory base {:x} offset {} size {} to host",
		     base, key_val * entry_size, entry_size);
	return value_buffer.data();
}

long nv_gpu_per_thread_array_map_impl::elem_update(const void *key,
						   const void *value,
						   uint64_t flags)
{
	if (unlikely(!check_update_flags(flags)))
		return -EINVAL;
	auto key_val = *(uint32_t *)key;
	if (unlikely(key_val < max_entries && flags == BPF_NOEXIST))
		return -EEXIST;
	if (unlikely(key_val >= max_entries))
		return -E2BIG;
	if (server_gpu_shared_mem == 0)
		return -ENOMEM;
	if (auto err = cuMemcpyHtoD((CUdeviceptr)server_gpu_shared_mem +
					    key_val * entry_size,
				    value, entry_size);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR("Unable to copy {} bytes from host to GPU: {}",
			     entry_size, (int)err);
		return -EINVAL;
	}
	// Memory barrier: ensure CPU data is visible to GPU
	std::atomic_thread_fence(std::memory_order_release);
	return 0;
}

long nv_gpu_per_thread_array_map_impl::elem_delete(const void *)
{
	return -EINVAL;
}

int nv_gpu_per_thread_array_map_impl::map_get_next_key(const void *key, void *next_key)
{
	auto &next_key_val = *(uint32_t *)next_key;

	if (key == nullptr) {
		next_key_val = 0;
		return 0;
	} else {
		auto key_val = *(uint32_t *)key;
		if (key_val >= max_entries) {
			next_key = 0;
			return 0;
		}
		if (key_val + 1 == max_entries)
			return -ENOENT;
		next_key_val = key_val + 1;
		return 0;
	}
}

nv_gpu_per_thread_array_map_impl::~nv_gpu_per_thread_array_map_impl()
{
	auto total_buffer_size =
		(uint64_t)entry_size * max_entries;
	bpftime::gpu::gdrcopy::destroy_gdrcopy_mapping_for_owner(
		this, "BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP", total_buffer_size);
	if (server_gpu_shared_mem != 0 &&
	    shm_holder.global_shared_memory.get_open_type() ==
		    shm_open_type::SHM_REMOVE_AND_CREATE) {
		if (auto err = cuMemFree(server_gpu_shared_mem);
		    err != CUDA_SUCCESS) {
			SPDLOG_WARN(
				"Unable to free CUDA memory for nv_gpu_per_thread_array_map_impl: {}",
				(int)err);
		}
	}
}
