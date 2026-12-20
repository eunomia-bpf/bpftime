#include "nv_gpu_array_map.hpp"
#include "bpftime_internal.h"
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "nv_gpu_gdrcopy.hpp"
#include "cuda.h"
#include "linux/bpf.h"
#include "spdlog/spdlog.h"
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

using namespace bpftime;

namespace
{
// Standard BPF array iteration: nullptr yields the first key, an
// out-of-range key restarts at zero, the last key returns -ENOENT.
int array_get_next_key(const void *key, void *next_key, uint64_t max_entries)
{
	auto &next_key_val = *static_cast<uint32_t *>(next_key);
	if (key == nullptr) {
		next_key_val = 0;
		return 0;
	}
	auto key_val = *static_cast<const uint32_t *>(key);
	if (key_val >= max_entries) {
		next_key_val = 0;
		return 0;
	}
	if (key_val + 1 == max_entries)
		return -ENOENT;
	next_key_val = key_val + 1;
	return 0;
}

// BPF map-type name used in logs and GDRCopy hooks.
const char *gpu_array_type_name(nv_gpu_array_mode mode)
{
	return mode == nv_gpu_array_mode::per_thread ?
		       "BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP" :
		       "BPF_MAP_TYPE_GPU_ARRAY_MAP";
}
} // namespace

nv_gpu_device_array_map_impl::nv_gpu_device_array_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint64_t value_size,
	uint64_t max_entries, nv_gpu_array_mode mode, uint64_t thread_count)
	: gpu_mem_handle{}, server_gpu_shared_mem(0),
	  owner_cuda_context(nullptr), agent_cuda_context(nullptr),
	  agent_stream(nullptr),
	  max_entries(max_entries),
	  thread_count(mode == nv_gpu_array_mode::per_thread &&
				      thread_count > 0 ?
			      thread_count :
			      1),
	  entry_size(this->thread_count * value_size), mode(mode),
	  value_buffer(memory.get_segment_manager())
{
	// Record the CUDA context that owns the device memory on server side
	if (mode == nv_gpu_array_mode::shared &&
	    shm_holder.global_shared_memory.get_open_type() !=
		    shm_open_type::SHM_OPEN_ONLY) {
		cuCtxGetCurrent(&owner_cuda_context);
		if (!owner_cuda_context) {
			SPDLOG_WARN(
				"Owner CUDA context not set at init; CUDA calls may fail");
		}
	}
	value_buffer.resize(entry_size);
	auto total_buffer_size = entry_size * max_entries;
	SPDLOG_INFO(
		"Initializing map type of {} (device), total_buffer_size={}",
		gpu_array_type_name(mode), total_buffer_size);
	if (auto err = cuMemAlloc(&server_gpu_shared_mem, total_buffer_size);
	    err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to allocate GPU buffer for nv_gpu_device_array_map_impl: {}",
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
			"Unable to open CUDA IPC handle for nv_gpu_device_array_map_impl: {}",
			(int)err);
		cuMemFree(server_gpu_shared_mem);
		server_gpu_shared_mem = 0;
		return;
	}
}

CUdeviceptr nv_gpu_device_array_map_impl::
	try_initialize_for_agent_and_get_mapped_address()
{
	if (server_gpu_shared_mem == 0)
		return 0;
	if (shm_holder.global_shared_memory.get_open_type() !=
	    shm_open_type::SHM_OPEN_ONLY) {
		return server_gpu_shared_mem;
	}
	return static_cast<CUdeviceptr>(
		g_local_gpu_devptr_cache.get_or_init(cache_token, [&]() -> CUdeviceptr {
			SPDLOG_INFO(
				"Initializing nv_gpu_device_array_map_impl at pid {}",
				getpid());
			if (mode == nv_gpu_array_mode::per_thread) {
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
				SPDLOG_INFO(
					"Mapped GPU memory for gpu array map: {}",
					ptr);
				return ptr;
			}

			if (auto err = cuInit(0); err != CUDA_SUCCESS) {
				SPDLOG_ERROR("cuInit failed: {}", (int)err);
				return 0;
			}

			int env_dev = -1;
			if (const char *p = getenv("BPFTIME_CUDA_DEVICE"); p) {
				int v = -1;
				const char *end = p + std::strlen(p);
				if (auto [e, ec] = std::from_chars(p, end, v);
				    ec == std::errc{} && e == end && v >= 0)
					env_dev = v;
			}
			int count = 0;
			if (cuDeviceGetCount(&count) != CUDA_SUCCESS ||
			    count <= 0)
				count = 1;

			// Try current context first if available.
			CUdeviceptr ptr = 0;
			CUcontext prev_ctx = nullptr;
			cuCtxGetCurrent(&prev_ctx);
			if (prev_ctx != nullptr) {
				auto err2 = cuIpcOpenMemHandle(
					&ptr, gpu_mem_handle,
					CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
				if (err2 == CUDA_SUCCESS) {
					agent_cuda_context = prev_ctx;
				} else {
					ptr = 0;
				}
			}

			// Otherwise probe devices by temporarily setting their
			// primary ctx.
			if (ptr == 0) {
				for (int i = -1; i < count; ++i) {
					int d = i < 0 ? env_dev : i;
					if (d < 0 || (i >= 0 && d == env_dev))
						continue;
					CUdevice dev = 0;
					if (cuDeviceGet(&dev, d) != CUDA_SUCCESS)
						continue;
					CUcontext ctx = nullptr;
					if (cuDevicePrimaryCtxRetain(&ctx, dev) !=
						    CUDA_SUCCESS ||
					    ctx == nullptr)
						continue;
					if (cuCtxSetCurrent(ctx) != CUDA_SUCCESS) {
						cuDevicePrimaryCtxRelease(dev);
						continue;
					}
					auto err2 = cuIpcOpenMemHandle(
						&ptr, gpu_mem_handle,
						CU_IPC_MEM_LAZY_ENABLE_PEER_ACCESS);
					if (err2 == CUDA_SUCCESS && ptr != 0) {
						agent_cuda_context = ctx;
						SPDLOG_INFO(
							"Mapped CUDA IPC handle on device {}",
							d);
						break;
					}
					ptr = 0;
					cuDevicePrimaryCtxRelease(dev);
				}
			}

			// Restore previous context for this thread.
			if (prev_ctx != nullptr)
				cuCtxSetCurrent(prev_ctx);

			if (ptr == 0 || agent_cuda_context == nullptr) {
				SPDLOG_ERROR(
					"Unable to map CUDA IPC memory for shared array map on any device");
				return 0;
			}

			// Create a private stream in the chosen agent context.
			if (agent_stream == nullptr) {
				CUcontext tmp_prev = nullptr;
				cuCtxGetCurrent(&tmp_prev);
				if (tmp_prev != agent_cuda_context)
					cuCtxSetCurrent(agent_cuda_context);
				CUresult err2 = cuStreamCreate(&agent_stream,
							       CU_STREAM_NON_BLOCKING);
				if (err2 != CUDA_SUCCESS ||
				    agent_stream == nullptr) {
					SPDLOG_ERROR(
						"Unable to create CUDA stream for agent: {}",
						(int)err2);
					if (tmp_prev != agent_cuda_context)
						cuCtxSetCurrent(tmp_prev);
					return 0;
				}
				if (tmp_prev != agent_cuda_context)
					cuCtxSetCurrent(tmp_prev);
			}

			SPDLOG_INFO("Mapped GPU memory for shared array map: {}",
				    (uintptr_t)ptr);
			return ptr;
		}));
}

void *nv_gpu_device_array_map_impl::elem_lookup(const void *key, int *err_out)
{
	auto key_val = *(uint32_t *)key;
	if (key_val >= max_entries) {
		if (err_out)
			*err_out = -ENOENT;
		return nullptr;
	}
	auto base = try_initialize_for_agent_and_get_mapped_address();
	bool agent_side = shm_holder.global_shared_memory.get_open_type() ==
			  shm_open_type::SHM_OPEN_ONLY;
	if (base == 0 ||
	    (mode == nv_gpu_array_mode::shared && agent_side &&
	     agent_cuda_context == nullptr)) {
		if (err_out)
			*err_out = server_gpu_shared_mem ? -EINVAL : -ENOMEM;
		return nullptr;
	}
	auto total_buffer_size = entry_size * max_entries;
	auto copy_offset_bytes = (uint64_t)key_val * entry_size;
	if (bpftime::gpu::gdrcopy::copy_from_device_to_host_with_gdrcopy(
		    this, gpu_array_type_name(mode), base, total_buffer_size,
		    copy_offset_bytes, value_buffer.data(), entry_size,
		    entry_size)) {
		return value_buffer.data();
	}

	if (mode == nv_gpu_array_mode::per_thread) {
		if (CUresult err = cuMemcpyDtoH(
			    value_buffer.data(),
			    (CUdeviceptr)base + copy_offset_bytes, entry_size);
		    err != CUDA_SUCCESS) {
			SPDLOG_ERROR(
				"Unable to copy bytes from GPU to host: {}",
				(int)err);
			if (err_out)
				*err_out = -EINVAL;
			return nullptr;
		}
		// Memory barrier: ensure GPU data is visible to CPU
		std::atomic_thread_fence(std::memory_order_acquire);
		SPDLOG_DEBUG(
			"Copied GPU memory base {:x} offset {} size {} to host",
			base, copy_offset_bytes, entry_size);
		return value_buffer.data();
	}

	// Synchronized memcpy implicitly synchronizes with the default stream.
	// To avoid deadlocks between memcpy and the kernel launched by the
	// user, the agent copies on a separate non-blocking stream.
	CUcontext target_ctx =
		agent_side ? agent_cuda_context : owner_cuda_context;
	cuCtxPushCurrent_v2(target_ctx);

	CUresult err = CUDA_SUCCESS;
	if (agent_side) {
		cuMemcpyDtoHAsync_v2(value_buffer.data(),
				     (CUdeviceptr)base + copy_offset_bytes,
				     entry_size, agent_stream);
		err = cuStreamSynchronize(agent_stream);
	} else {
		err = cuMemcpyDtoH(value_buffer.data(),
				   (CUdeviceptr)base + copy_offset_bytes,
				   entry_size);
	}

	if (err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to copy bytes from GPU to host with stream {}: {}",
			(intptr_t)agent_stream, (int)err);
		cuCtxPopCurrent(&target_ctx);
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	cuCtxPopCurrent(&target_ctx);
	SPDLOG_DEBUG("Copied GPU memory base {:x} offset {} size {} to host",
		     base, copy_offset_bytes, entry_size);
	return value_buffer.data();
}

long nv_gpu_device_array_map_impl::elem_update(const void *key,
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
	auto copy_offset_bytes = (uint64_t)key_val * entry_size;

	if (mode == nv_gpu_array_mode::per_thread) {
		if (server_gpu_shared_mem == 0)
			return -ENOMEM;
		if (auto err = cuMemcpyHtoD(
			    (CUdeviceptr)server_gpu_shared_mem +
				    copy_offset_bytes,
			    value, entry_size);
		    err != CUDA_SUCCESS) {
			SPDLOG_ERROR(
				"Unable to copy {} bytes from host to GPU: {}",
				entry_size, (int)err);
			return -EINVAL;
		}
		// Memory barrier: ensure CPU data is visible to GPU
		std::atomic_thread_fence(std::memory_order_release);
		return 0;
	}

	auto base = try_initialize_for_agent_and_get_mapped_address();
	bool agent_side = shm_holder.global_shared_memory.get_open_type() ==
			  shm_open_type::SHM_OPEN_ONLY;
	if (base == 0 || (agent_side && agent_cuda_context == nullptr))
		return server_gpu_shared_mem == 0 ? -ENOMEM : -EINVAL;
	CUcontext target_ctx =
		agent_side ? agent_cuda_context : owner_cuda_context;

	cuCtxPushCurrent_v2(target_ctx);

	CUresult err = CUDA_SUCCESS;
	if (agent_side) {
		cuMemcpyHtoDAsync_v2((CUdeviceptr)base + copy_offset_bytes,
				     value, entry_size, agent_stream);
		err = cuStreamSynchronize(agent_stream);
	} else {
		err = cuMemcpyHtoD((CUdeviceptr)base + copy_offset_bytes,
				   value, entry_size);
	}

	if (err != CUDA_SUCCESS) {
		SPDLOG_ERROR(
			"Unable to copy {} bytes from host to GPU with stream {}: {}",
			entry_size, (intptr_t)agent_stream, (int)err);
		cuCtxPopCurrent(&target_ctx);
		return -EINVAL;
	}
	cuCtxPopCurrent(&target_ctx);
	return 0;
}

long nv_gpu_device_array_map_impl::elem_delete(const void *)
{
	return -EINVAL;
}

int nv_gpu_device_array_map_impl::map_get_next_key(const void *key,
						   void *next_key)
{
	return array_get_next_key(key, next_key, max_entries);
}

nv_gpu_device_array_map_impl::~nv_gpu_device_array_map_impl()
{
	auto total_buffer_size = entry_size * max_entries;
	bpftime::gpu::gdrcopy::destroy_gdrcopy_mapping_for_owner(
		this, gpu_array_type_name(mode), total_buffer_size);
	if (mode == nv_gpu_array_mode::per_thread) {
		if (server_gpu_shared_mem != 0 &&
		    shm_holder.global_shared_memory.get_open_type() ==
			    shm_open_type::SHM_REMOVE_AND_CREATE) {
			if (auto err = cuMemFree(server_gpu_shared_mem);
			    err != CUDA_SUCCESS) {
				SPDLOG_WARN(
					"Unable to free CUDA memory for nv_gpu_device_array_map_impl: {}",
					(int)err);
			}
		}
		return;
	}
	if (shm_holder.global_shared_memory.get_open_type() !=
	    shm_open_type::SHM_OPEN_ONLY) {
		if (server_gpu_shared_mem == 0)
			return;
		// Server side: free device memory in the owning context.
		CUcontext prev_ctx = nullptr;
		bool did_switch_ctx = false;
		if (owner_cuda_context) {
			cuCtxGetCurrent(&prev_ctx);
			if (prev_ctx != owner_cuda_context) {
				cuCtxSetCurrent(owner_cuda_context);
				did_switch_ctx = true;
			}
		}
		if (auto err = cuMemFree(server_gpu_shared_mem);
		    err != CUDA_SUCCESS) {
			SPDLOG_WARN(
				"Unable to free CUDA memory for nv_gpu_device_array_map_impl: {}",
				(int)err);
		}
		if (did_switch_ctx) {
			cuCtxSetCurrent(prev_ctx);
		}
	} else if (agent_stream) {
		// Agent side: nothing allocated here; mapping closed by CUDA
		// context.
		cuStreamDestroy(agent_stream);
	}
}

nv_gpu_host_array_map_impl::nv_gpu_host_array_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint64_t value_size,
	uint64_t max_entries, uint64_t thread_count)
	: data_buffer(memory.get_segment_manager()),
	  max_entries(max_entries),
	  thread_count(thread_count > 0 ? thread_count : 1)
{
	entry_size = this->thread_count * value_size;
	auto total_buffer_size = entry_size * max_entries;
	SPDLOG_INFO(
		"Initializing GPU host array map, total_buffer_size={}",
		total_buffer_size);

	// Allocate in boost::interprocess shared memory
	data_buffer.resize(total_buffer_size);
	std::memset(data_buffer.data(), 0, total_buffer_size);
}

void *nv_gpu_host_array_map_impl::elem_lookup(const void *key, int *err_out)
{
	auto key_val = *(uint32_t *)key;
	if (key_val >= max_entries) {
		if (err_out)
			*err_out = -ENOENT;
		return nullptr;
	}
	// Memory barrier: ensure we see latest GPU writes
	std::atomic_thread_fence(std::memory_order_acquire);
	return data_buffer.data() + (uint64_t)key_val * entry_size;
}

long nv_gpu_host_array_map_impl::elem_update(const void *key, const void *value,
					     uint64_t flags)
{
	if (unlikely(!check_update_flags(flags)))
		return -EINVAL;
	auto key_val = *(uint32_t *)key;
	if (unlikely(key_val < max_entries && flags == BPF_NOEXIST))
		return -EEXIST;
	if (unlikely(key_val >= max_entries))
		return -E2BIG;
	std::memcpy(data_buffer.data() + (uint64_t)key_val * entry_size, value,
		    entry_size);
	// Memory barrier: ensure CPU writes are visible to GPU
	std::atomic_thread_fence(std::memory_order_release);
	return 0;
}

long nv_gpu_host_array_map_impl::elem_delete(const void *)
{
	return -EINVAL;
}

int nv_gpu_host_array_map_impl::map_get_next_key(const void *key,
						 void *next_key)
{
	return array_get_next_key(key, next_key, max_entries);
}

CUdeviceptr
nv_gpu_host_array_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	if (shm_holder.global_shared_memory.get_open_type() !=
	    shm_open_type::SHM_OPEN_ONLY) {
		return (CUdeviceptr)data_buffer.data();
	}
	return static_cast<CUdeviceptr>(
		g_local_gpu_devptr_cache.get_or_init(cache_token, [&]() {
			SPDLOG_INFO(
				"Initializing nv_gpu_host_array_map_impl at pid {}, shared mem addr={:x}",
				getpid(), (uintptr_t)data_buffer.data());
			CUdeviceptr gpu_ptr = 0;
			auto err = cuMemHostGetDevicePointer(
				&gpu_ptr, data_buffer.data(), 0);
			if (err != CUDA_SUCCESS || gpu_ptr == 0) {
				SPDLOG_ERROR(
					"Unable to convert cpu ptr {:x} to gpu ptr: {}",
					(uintptr_t)data_buffer.data(),
					(int)err);
				return (CUdeviceptr)0;
			}
			SPDLOG_INFO(
				"Mapped shared memory for GPU access: cpu={:x}, gpu={:x}",
				(uintptr_t)data_buffer.data(),
				(uintptr_t)gpu_ptr);
			return gpu_ptr;
		}));
}
