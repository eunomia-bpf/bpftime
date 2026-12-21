#include "nv_gpu_ringbuf_map.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "cuda.h"
#include "spdlog/spdlog.h"
#include <atomic>
#include <cerrno>
#include <cstring>
using namespace bpftime;

nv_gpu_ringbuf_map_impl::nv_gpu_ringbuf_map_impl(uint8_t *buf,
						 uint64_t value_size,
						 uint64_t max_entries,
						 uint64_t thread_count)
	: data_buffer_offset(reinterpret_cast<uintptr_t>(buf) -
			     reinterpret_cast<uintptr_t>(this)),
	  value_size(value_size), max_entries(max_entries),
	  thread_count(thread_count)
{
	entry_size = (value_size + sizeof(uint64_t)) * max_entries +
		     sizeof(ringbuf_header);
}

CUdeviceptr
nv_gpu_ringbuf_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	// The creator (including CREATE_OR_OPEN) only drains host data.
	// Only an attaching process registers the segment for device access.
	if (bpftime_shm_open_type(bpftime_mode()) !=
	    shm_open_type::SHM_OPEN_ONLY) {
		return (CUdeviceptr)data_buffer();
	}
	return static_cast<CUdeviceptr>(
		g_local_gpu_devptr_cache.get_or_init(cache_token, [&]() {
			SPDLOG_INFO(
				"Initializing nv_gpu_ringbuf_map_impl at pid {}",
				getpid());
			CUdeviceptr device_ptr = 0;
			if (auto err = cuMemHostGetDevicePointer(
				    &device_ptr, (void *)data_buffer(), 0);
			    err != CUDA_SUCCESS) {
				SPDLOG_ERROR(
					"Unable to map host ringbuf buffer into device address space, error={}",
					(int)err);
				return (CUdeviceptr)0;
			}
			SPDLOG_INFO("Mapped GPU memory for gpu ringbuf map: {}",
				    (uintptr_t)device_ptr);
			return device_ptr;
		}));
}

int nv_gpu_ringbuf_map_impl::drain_data(
	const std::function<void(const void *, uint64_t)> &fn)
{
	// Memory barrier: ensure we see latest GPU writes before reading header
	std::atomic_thread_fence(std::memory_order_acquire);
	for (uint64_t i = 0; i < thread_count; i++) {
		auto header = (ringbuf_header *)(uintptr_t)(data_buffer() +
							    i * entry_size);
		if (header->dirty) {
			SPDLOG_WARN("Ignored dirty pages");
			return 0;
		}
		if (header->head != header->tail) {
			// Got data!
			auto real_head = header->head % max_entries;
			__atomic_fetch_add(&header->head, 1, __ATOMIC_SEQ_CST);
			auto buffer_start =
				((char *)header) + sizeof(ringbuf_header) +
				real_head * (value_size + sizeof(uint64_t));
			fn(buffer_start + sizeof(uint64_t),
			   *(uint64_t *)(uintptr_t)buffer_start);
		}
	}

	return 0;
}

nv_gpu_ringbuf_map_impl::~nv_gpu_ringbuf_map_impl()
{
}

void *nv_gpu_ringbuf_map_impl::elem_lookup(const void *, int *err_out)
{
	SPDLOG_ERROR("Element lookup is not supported by gpu ringbuf map");
	if (err_out)
		*err_out = -ENOTSUP;
	return nullptr;
}

long nv_gpu_ringbuf_map_impl::elem_update(const void *, const void *, uint64_t)
{
	SPDLOG_ERROR("Element update is not supported by gpu ringbuf map");
	return -ENOTSUP;
}

long nv_gpu_ringbuf_map_impl::elem_delete(const void *)
{
	SPDLOG_ERROR("Element delete is not supported by gpu ringbuf map");
	return -ENOTSUP;
}

int nv_gpu_ringbuf_map_impl::map_get_next_key(const void *, void *)
{
	SPDLOG_ERROR("Get next key is not supported by gpu ringbuf map");
	return -ENOTSUP;
}
