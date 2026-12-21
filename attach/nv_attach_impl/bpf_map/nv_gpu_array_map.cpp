#include "nv_gpu_array_map.hpp"
#include "bpftime_internal.h"
#include "bpftime_shm.hpp"
#include "bpftime_config.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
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
// Keep an imported pointer and its private stream in the same slot. A
// token-only pointer cache would outlive the mapping when the slot is reused.
struct device_view {
	std::atomic<uint64_t> token;
	CUdeviceptr allocation;
	CUcontext context;
	CUstream stream;
	int retained_device_plus_one;
	bool imported;

	void clear()
	{
		if (allocation) {
			bool pushed = context &&
				      cuCtxPushCurrent(context) == CUDA_SUCCESS;
			gpu::gdrcopy::destroy_gdrcopy_mapping_for_owner(
				this, "GPU array", 0);
			if (stream)
				cuStreamDestroy(stream);
			auto err = imported ? cuIpcCloseMemHandle(allocation) :
					      cuMemFree(allocation);
			if (err != CUDA_SUCCESS)
				SPDLOG_WARN("Unable to release GPU memory: {}",
					    (int)err);
			if (pushed)
				cuCtxPopCurrent(&context);
		}
		if (retained_device_plus_one)
			cuDevicePrimaryCtxRelease(retained_device_plus_one - 1);
		allocation = 0;
		context = nullptr;
		stream = nullptr;
		retained_device_plus_one = 0;
		imported = false;
	}

	// Shared instance tokens are even. An odd token marks a local
	// transition, so concurrent first users can fail without waiting.
	bool claim(uint64_t old)
	{
		if ((old & 1) || !token.compare_exchange_strong(
					 old, 1, std::memory_order_acq_rel))
			return false;
		clear();
		return true;
	}

	template <typename Init>
	CUdeviceptr get_or_init(uint64_t generation, Init init)
	{
		auto old = token.load(std::memory_order_acquire);
		if (old == generation)
			return allocation;
		// A new generation can reuse a slot retired in another process.
		if (!claim(old))
			return 0;
		imported = true;
		allocation = init();
		if (!allocation)
			clear();
		token.store(allocation ? generation : 0,
			    std::memory_order_release);
		return allocation;
	}

	void release(uint64_t generation)
	{
		if (claim(generation))
			token.store(0, std::memory_order_release);
	}
};
device_view views[MAX_MAX_FD_COUNT];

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
	uint8_t *buf, uint32_t slot, uint64_t value_size, uint64_t max_entries,
	nv_gpu_array_mode mode, uint64_t thread_count)
	: gpu_mem_handle{}, slot(slot), max_entries(max_entries),
	  thread_count(mode == nv_gpu_array_mode::per_thread &&
				       thread_count > 0 ?
			       thread_count :
			       1),
	  entry_size(this->thread_count * value_size), mode(mode),
	  value_buffer_offset(reinterpret_cast<uintptr_t>(buf) -
			      reinterpret_cast<uintptr_t>(this))
{
	// A dup can keep the original allocation alive after its fd is
	// reused. Reserve a free view without evicting that generation.
	for (uint32_t i = 0; i < MAX_MAX_FD_COUNT; ++i) {
		this->slot = (slot + i) % MAX_MAX_FD_COUNT;
		if (views[this->slot].claim(0))
			break;
		if (i + 1 == MAX_MAX_FD_COUNT)
			return;
	}
	auto &view = views[this->slot];
	auto &server_gpu_shared_mem = view.allocation;
	auto &owner_cuda_context = view.context;
	cuCtxGetCurrent(&owner_cuda_context);
	if (!owner_cuda_context)
		SPDLOG_WARN("Owner CUDA context not set at init");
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
		view.token.store(0, std::memory_order_release);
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
		view.clear();
	}
	view.token.store(server_gpu_shared_mem ? cache_token : 0,
			 std::memory_order_release);
}

CUdeviceptr
nv_gpu_device_array_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	if (retired.load(std::memory_order_acquire)) {
		release_local_view();
		return 0;
	}
	if (bpftime_shm_open_type(bpftime_mode()) !=
	    shm_open_type::SHM_OPEN_ONLY)
		return views[slot].token == cache_token ?
			       views[slot].allocation :
			       0;
	auto &view = views[slot];
	auto ptr = view.get_or_init(
		cache_token, [&]() -> CUdeviceptr {
			auto &agent_cuda_context = view.context;
			auto &agent_stream = view.stream;
			SPDLOG_INFO(
				"Initializing nv_gpu_device_array_map_impl at pid {}",
				getpid());
			if (mode == nv_gpu_array_mode::per_thread) {
				cuCtxGetCurrent(&agent_cuda_context);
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
						view.retained_device_plus_one = dev + 1;
						SPDLOG_INFO(
							"Mapped CUDA IPC handle on device {}",
							d);
						break;
					}
					ptr = 0;
					cuDevicePrimaryCtxRelease(dev);
				}
			}

			// Create the stream while the importing context is current.
			if (ptr && (cuStreamCreate(&agent_stream,
						   CU_STREAM_NON_BLOCKING) !=
					    CUDA_SUCCESS ||
				    !agent_stream)) {
				cuIpcCloseMemHandle(ptr);
				ptr = 0;
			}
			cuCtxSetCurrent(prev_ctx);
			if (!ptr)
				SPDLOG_ERROR(
					"Unable to initialize GPU array view");
			return ptr;
		});
	// An import may have overlapped retirement.
	if (retired.load(std::memory_order_acquire)) {
		release_local_view();
		return 0;
	}
	return ptr;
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
	auto target_ctx = base ? views[slot].context : nullptr;
	auto agent_stream = base ? views[slot].stream : nullptr;
	bool agent_side = bpftime_shm_open_type(bpftime_mode()) ==
			  shm_open_type::SHM_OPEN_ONLY;
	if (base == 0 || (mode == nv_gpu_array_mode::shared && agent_side &&
			  target_ctx == nullptr)) {
		if (err_out)
			*err_out = agent_side ? -EINVAL : -ENOMEM;
		return nullptr;
	}
	auto total_buffer_size = entry_size * max_entries;
	auto copy_offset_bytes = (uint64_t)key_val * entry_size;
	if (bpftime::gpu::gdrcopy::copy_from_device_to_host_with_gdrcopy(
		    &views[slot], gpu_array_type_name(mode), base,
		    total_buffer_size, copy_offset_bytes, value_buffer(),
		    entry_size, entry_size)) {
		return value_buffer();
	}

	if (mode == nv_gpu_array_mode::per_thread) {
		if (CUresult err = cuMemcpyDtoH(
			    value_buffer(),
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
		return value_buffer();
	}

	// Synchronized memcpy implicitly synchronizes with the default stream.
	// To avoid deadlocks between memcpy and the kernel launched by the
	// user, the agent copies on a separate non-blocking stream.
	cuCtxPushCurrent_v2(target_ctx);

	CUresult err = CUDA_SUCCESS;
	if (agent_side) {
		cuMemcpyDtoHAsync_v2(value_buffer(),
				     (CUdeviceptr)base + copy_offset_bytes,
				     entry_size, agent_stream);
		err = cuStreamSynchronize(agent_stream);
	} else {
		err = cuMemcpyDtoH(value_buffer(),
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
	return value_buffer();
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
		auto base = try_initialize_for_agent_and_get_mapped_address();
		if (!base)
			return -ENOMEM;
		if (auto err = cuMemcpyHtoD(base + copy_offset_bytes, value,
					    entry_size);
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
	auto target_ctx = base ? views[slot].context : nullptr;
	auto agent_stream = base ? views[slot].stream : nullptr;
	bool agent_side = bpftime_shm_open_type(bpftime_mode()) ==
			  shm_open_type::SHM_OPEN_ONLY;
	if (base == 0 || (agent_side && target_ctx == nullptr))
		return agent_side ? -EINVAL : -ENOMEM;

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
	retire();
	release_local_view();
}

void nv_gpu_device_array_map_impl::release_local_view() const
{
	views[slot].release(cache_token);
}

void nv_gpu_device_array_map_impl::release_all_local_views()
{
	// The last reference may have been dropped elsewhere. Its slab can
	// already be gone, so teardown only consults process-local state.
	for (auto &view : views) {
		auto token = view.token.load(std::memory_order_acquire);
		if (token)
			view.release(token);
	}
}

nv_gpu_host_array_map_impl::nv_gpu_host_array_map_impl(uint8_t *buf,
						       uint64_t value_size,
						       uint64_t max_entries,
						       uint64_t thread_count)
	: data_buffer_offset(reinterpret_cast<uintptr_t>(buf) -
			     reinterpret_cast<uintptr_t>(this)),
	  max_entries(max_entries),
	  thread_count(thread_count > 0 ? thread_count : 1)
{
	entry_size = this->thread_count * value_size;
	auto total_buffer_size = entry_size * max_entries;
	SPDLOG_INFO("Initializing GPU host array map, total_buffer_size={}",
		    total_buffer_size);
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
	return data_buffer() + (uint64_t)key_val * entry_size;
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
	std::memcpy(data_buffer() + (uint64_t)key_val * entry_size, value,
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
	if (bpftime_shm_open_type(bpftime_mode()) !=
	    shm_open_type::SHM_OPEN_ONLY) {
		return (CUdeviceptr)data_buffer();
	}
	return static_cast<
		CUdeviceptr>(g_local_gpu_devptr_cache.get_or_init(cache_token, [&]() {
		SPDLOG_INFO(
			"Initializing nv_gpu_host_array_map_impl at pid {}, shared mem addr={:x}",
			getpid(), (uintptr_t)data_buffer());
		CUdeviceptr gpu_ptr = 0;
		auto err =
			cuMemHostGetDevicePointer(&gpu_ptr, data_buffer(), 0);
		if (err != CUDA_SUCCESS || gpu_ptr == 0) {
			SPDLOG_ERROR(
				"Unable to convert cpu ptr {:x} to gpu ptr: {}",
				(uintptr_t)data_buffer(), (int)err);
			return (CUdeviceptr)0;
		}
		SPDLOG_INFO(
			"Mapped shared memory for GPU access: cpu={:x}, gpu={:x}",
			(uintptr_t)data_buffer(), (uintptr_t)gpu_ptr);
		return gpu_ptr;
	}));
}
