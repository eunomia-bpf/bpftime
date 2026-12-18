#include "nv_gpu_ringbuf_map.hpp"
#include "bpftime_shm_internal.hpp"
#include "cuda.h"
#include "spdlog/spdlog.h"
#include <atomic>
#include <cerrno>
#include <cstring>
#include <stdexcept>
using namespace bpftime;

nv_gpu_ringbuf_map_impl::nv_gpu_ringbuf_map_impl(
	boost::interprocess::managed_shared_memory &memory, uint64_t value_size,
	uint64_t max_entries, uint64_t thread_count)
	: data_buffer(memory.get_segment_manager()),
	  value_size(value_size), max_entries(max_entries),
	  thread_count(thread_count)
{
	entry_size = (value_size + sizeof(uint64_t)) * max_entries +
		     sizeof(ringbuf_header);
	data_buffer.resize(entry_size * thread_count);
}

CUdeviceptr
nv_gpu_ringbuf_map_impl::try_initialize_for_agent_and_get_mapped_address()
{
	if (shm_holder.global_shared_memory.get_open_type() ==
	    shm_open_type::SHM_REMOVE_AND_CREATE) {
		return (CUdeviceptr)data_buffer.data();
	}
	return static_cast<CUdeviceptr>(
		local_gpu_devptr_cache::instance().get_or_init(this, [&]() {
			SPDLOG_INFO(
				"Initializing nv_gpu_ringbuf_map_impl at pid {}",
				getpid());
			CUdeviceptr device_ptr = 0;
			if (auto err = cuMemHostGetDevicePointer(
				    &device_ptr, (void *)data_buffer.data(), 0);
			    err != CUDA_SUCCESS) {
				SPDLOG_ERROR(
					"Unable to map host ringbuf buffer into device address space, error={}",
					(int)err);
				throw std::runtime_error(
					"Unable to map host ringbuf buffer into device address space");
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
		auto header = (ringbuf_header *)(uintptr_t)(data_buffer.data() +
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
	local_gpu_devptr_cache::instance().erase(this);
}

void *nv_gpu_ringbuf_map_impl::elem_lookup(const void *key)
{
	SPDLOG_ERROR("Element lookup is not supported by gpu ringbuf map");
	errno = -ENOTSUP;
	return nullptr;
}

long nv_gpu_ringbuf_map_impl::elem_update(const void *key, const void *value,
					  uint64_t flags)
{
	SPDLOG_ERROR("Element update is not supported by gpu ringbuf map");
	errno = -ENOTSUP;
	return -1;
}

long nv_gpu_ringbuf_map_impl::elem_delete(const void *key)
{
	SPDLOG_ERROR("Element delete is not supported by gpu ringbuf map");
	errno = -ENOTSUP;
	return -1;
}

int nv_gpu_ringbuf_map_impl::map_get_next_key(const void *key, void *next_key)
{
	SPDLOG_ERROR("Get next key is not supported by gpu ringbuf map");
	errno = -ENOTSUP;
	return -1;
}
