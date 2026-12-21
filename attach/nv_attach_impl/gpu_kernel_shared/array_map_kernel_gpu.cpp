/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "cuda.h"
#include "spdlog/spdlog.h"
#include "array_map_kernel_gpu.hpp"
#include "bpftime_shm.hpp"
#include "bpftime_config.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpf_attach_ctx.hpp"
#include <cerrno>
#include <cstdlib>
#if __linux__
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

#ifndef roundup
#define roundup(x, y)                                                          \
	({                                                                     \
		const decltype(y) __y = y;                                     \
		(((x) + (__y - 1)) / __y) * __y;                               \
	})
#endif // roundup

namespace bpftime
{

static size_t bpf_map_mmap_sz(unsigned int value_sz, unsigned int max_entries)
{
	const long page_sz = sysconf(_SC_PAGE_SIZE);
	size_t map_sz;

	map_sz = (size_t)roundup(value_sz, 8) * max_entries;
	map_sz = roundup(map_sz, page_sz);
	return map_sz;
}

namespace
{
// Descriptors and mapped addresses are valid only in the opening process.
struct kernel_view {
	uint64_t token;
	void *base;
	size_t bytes;
	int fd;
	bool registered;

	void clear()
	{
		if (!token)
			return;
		if (registered)
			cuMemHostUnregister(base);
		if (base)
			munmap(base, bytes);
		close(fd);
		*this = {};
	}
};
kernel_view views[MAX_MAX_FD_COUNT];
} // namespace

int array_map_kernel_gpu_impl::init_map_fd()
{
	auto &view = views[slot];
	if (view.token == cache_token)
		return 0;
	view.clear();
	int fd = bpf_map_get_fd_by_id(kernel_map_id);
	if (fd < 0)
		return fd == -1 && errno > 0 ? -errno : fd;
	bpf_map_info info = {};
	unsigned int len = sizeof(info);
	int rc = bpf_obj_get_info_by_fd(fd, &info, &len);
	if (rc < 0 || info.value_size != _value_size ||
	    info.max_entries != _max_entries) {
		close(fd);
		return rc < 0 ? rc : -EINVAL;
	}
	auto bytes = bpf_map_mmap_sz(_value_size, _max_entries);
	int prot = info.map_flags & BPF_F_RDONLY_PROG ? PROT_READ :
							PROT_READ | PROT_WRITE;
	void *base = mmap(nullptr, bytes, prot, MAP_SHARED, fd, 0);
	// The host operations can fall back to descriptor access.
	view = { cache_token, base == MAP_FAILED ? nullptr : base, bytes, fd,
		 false };
	return 0;
}

array_map_kernel_gpu_impl::array_map_kernel_gpu_impl(uint8_t *buf,
						     uint32_t slot,
						     uint32_t km_id,
						     uint32_t value_size,
						     uint32_t max_entries)
	: value_data_offset(reinterpret_cast<uintptr_t>(buf) -
			    reinterpret_cast<uintptr_t>(this)),
	  _value_size(value_size), _max_entries(max_entries), slot(slot),
	  kernel_map_id(km_id), has_kernel_map(km_id > 0)
{
}

void *array_map_kernel_gpu_impl::elem_lookup(const void *key, int *err_out)
{
	if (!has_kernel_map) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries) {
			if (err_out)
				*err_out = -ENOENT;
			return nullptr;
		}
		return &value_data()[key_val * _value_size];
	}
	if (int rc = init_map_fd(); rc < 0) {
		if (err_out)
			*err_out = rc;
		return nullptr;
	}
	SPDLOG_DEBUG("Run lookup of shared array map, key={:x}",
		     (uintptr_t)key);
	if (auto *mmap_ptr = views[slot].base) {
		auto key_val = *(uint32_t *)key;

		SPDLOG_DEBUG("mmap handled, key={}", key_val);
		if (key_val >= _max_entries) {
			SPDLOG_DEBUG("Returned ENOENT");
			if (err_out)
				*err_out = -ENOENT;
			return nullptr;
		}
		auto result = &((uint8_t *)mmap_ptr)[key_val * _value_size];
		SPDLOG_DEBUG("Returned value addr: {:x}", (uintptr_t)result);
		return result;
	}
	// fallback to read kernel maps
	int res = bpf_map_lookup_elem(views[slot].fd, key, value_data());
	if (res < 0) {
		if (err_out)
			*err_out = res == -1 && errno > 0 ? -errno : res;
		return nullptr;
	}
	return (void *)value_data();
}

long array_map_kernel_gpu_impl::elem_update(const void *key, const void *value,
					    uint64_t flags)
{
	if (!has_kernel_map) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return -ENOENT;
		std::copy((uint8_t *)value, (uint8_t *)value + _value_size,
			  &value_data()[key_val * _value_size]);
		return 0;
	}
	if (int rc = init_map_fd(); rc < 0)
		return rc;
	if (auto *mmap_ptr = views[slot].base) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return -ENOENT;
		std::copy((uint8_t *)value, (uint8_t *)value + _value_size,
			  &((uint8_t *)mmap_ptr)[key_val * _value_size]);
		return 0;
	}
	// fallback to read kernel maps
	return bpf_map_update_elem(views[slot].fd, key, value, flags);
}

long array_map_kernel_gpu_impl::elem_delete(const void *key)
{
	if (!has_kernel_map) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return -ENOENT;
		memset(&value_data()[key_val * _value_size], 0, _value_size);
		return 0;
	}
	if (int rc = init_map_fd(); rc < 0)
		return rc;
	if (auto *mmap_ptr = views[slot].base) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return -ENOENT;
		memset(&((uint8_t *)mmap_ptr)[key_val * _value_size], 0,
		       _value_size);
		return 0;
	}
	// fallback to read kernel maps
	return bpf_map_delete_elem(views[slot].fd, key);
}

int array_map_kernel_gpu_impl::map_get_next_key(const void *key, void *next_key)
{
	// Not found
	if (key == nullptr || *(uint32_t *)key >= _max_entries) {
		*(uint32_t *)next_key = 0;
		return 0;
	}
	uint32_t deref_key = *(uint32_t *)key;
	// Last element
	if (deref_key == _max_entries - 1)
		return -ENOENT;
	auto key_val = *(uint32_t *)key;
	*(uint32_t *)next_key = key_val + 1;
	return 0;
}

array_map_kernel_gpu_impl::~array_map_kernel_gpu_impl()
{
	release_local_view();
}

void array_map_kernel_gpu_impl::release_local_view() const
{
	if (views[slot].token == cache_token)
		views[slot].clear();
}

CUdeviceptr
array_map_kernel_gpu_impl::try_initialize_for_agent_and_get_mapped_address()
{
	if (!has_kernel_map) {
		CUdeviceptr ptr = 0;
		if (cuMemHostGetDevicePointer(&ptr, value_data(), 0) !=
		    CUDA_SUCCESS)
			return 0;
		return ptr;
	}
	auto &view = views[slot];
	if (init_map_fd() < 0 || !view.base)
		return 0;
	if (!view.registered) {
		if (cuMemHostRegister(view.base, view.bytes,
				      CU_MEMHOSTREGISTER_PORTABLE |
					      CU_MEMHOSTREGISTER_DEVICEMAP) !=
		    CUDA_SUCCESS)
			return 0;
		view.registered = true;
	}
	CUdeviceptr ptr = 0;
	return cuMemHostGetDevicePointer(&ptr, view.base, 0) == CUDA_SUCCESS ?
		       ptr :
		       0;
}

} // namespace bpftime
