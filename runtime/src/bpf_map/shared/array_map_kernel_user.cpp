/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "spdlog/spdlog.h"
#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <bpf_map/shared/kernel_user_map_local.hpp>
#include <cerrno>
#include <cstring>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <sys/mman.h>
#include <unistd.h>

#ifndef roundup
#define roundup(x, y)                                                          \
	({                                                                     \
		const decltype(y) __y = y;                                     \
		(((x) + (__y - 1)) / __y) * __y;                               \
	})
#endif // roundup

namespace bpftime
{

namespace
{
struct kernel_array_local {
	int map_fd;
	void *mmap_ptr;
	size_t mmap_sz;
	uint32_t value_size;
	uint32_t max_entries;
};
constinit process_local_slot_table<kernel_array_local> g_kernel_array_local{};

void cleanup_kernel_array(kernel_array_local &e) noexcept
{
	if (e.mmap_ptr && e.mmap_sz > 0) {
		munmap(e.mmap_ptr, e.mmap_sz);
		e.mmap_ptr = nullptr;
		e.mmap_sz = 0;
	}
	detail::close_local_fd(e.map_fd);
}
const kernel_array_local *resolve_kernel_array(shm_map_slot slot, int km_id,
					       uint32_t vs, uint32_t me,
					       int *err_out) noexcept
{
	return g_kernel_array_local.get_or_init(
		slot, static_cast<uint32_t>(km_id),
		[&](kernel_array_local &out) noexcept -> int {
			const int fd = detail::open_kernel_map_fd(km_id);
			if (fd < 0)
				return fd;
			out = { fd, nullptr, 0, vs, me };
			bpf_map_info info{};
			unsigned int len = sizeof(info);
			if (bpf_obj_get_info_by_fd(fd, &info, &len) < 0) {
				SPDLOG_ERROR(
					"Failed to get info for kernel map id {}",
					km_id);
				return 0;
			}
			out.value_size = info.value_size;
			out.max_entries = info.max_entries;
			SPDLOG_DEBUG(
				"create kernel user array map value size {}, max entries {}",
				out.value_size, out.max_entries);
			const size_t sz = roundup(
				(size_t)roundup(out.value_size, 8) *
					out.max_entries,
				sysconf(_SC_PAGE_SIZE));
			SPDLOG_DEBUG(
				"mmap shared array map, fd={}, mmap_sz={}, name={}, value_size={}, flags={}",
				fd, sz, info.name, info.value_size,
				info.map_flags);
			void *res = mmap(nullptr, sz, PROT_READ | PROT_WRITE,
					 MAP_SHARED | MAP_ANONYMOUS, -1, 0);
			if (res == MAP_FAILED) {
				SPDLOG_ERROR(
					"Failed to mmap for kernel map id {}, err={}",
					km_id, errno);
				return 0;
			}
			const int prot = (info.map_flags & BPF_F_RDONLY_PROG) ?
						 PROT_READ :
						 (PROT_READ | PROT_WRITE);
			void *mapped = mmap(res, sz, prot,
					    MAP_SHARED | MAP_FIXED, fd, 0);
			if (mapped == MAP_FAILED) {
				SPDLOG_ERROR(
					"Failed to re-mmap for kernel map id {}, err={}, prot={}",
					km_id, errno, prot);
				munmap(res, sz);
				return 0;
			}
			out.mmap_ptr = mapped;
			out.mmap_sz = sz;
			return 0;
		},
		err_out);
}

// Kernel BPF_F_MMAPABLE arrays lay elements out every round_up(value_size, 8)
// bytes (kernel/bpf/arraymap.c), the same stride the mapping is sized with.
uint8_t *mmap_elem_ptr(const kernel_array_local &local,
		       const void *key) noexcept
{
	const auto k = *static_cast<const uint32_t *>(key);
	return k < local.max_entries ?
		       static_cast<uint8_t *>(local.mmap_ptr) +
			       static_cast<size_t>(k) *
				       roundup(local.value_size, 8) :
		       nullptr;
}
} // namespace

array_map_kernel_user_impl::array_map_kernel_user_impl(
	const shm_init_ctx &ctx, shm_map_slot local_slot, int km_id,
	uint32_t value_size, uint32_t max_entries)
	: value_data(1, ctx.segment_manager()), _value_size(value_size),
	  _max_entries(max_entries), kernel_map_id(km_id),
	  has_kernel_map(km_id > 0), local_slot_(local_slot)
{
	if (!has_kernel_map) {
		value_data.resize(static_cast<size_t>(_value_size) *
				  static_cast<size_t>(_max_entries));
		return;
	}
	bpf_map_info info{};
	if ((_value_size == 0 || _max_entries == 0) &&
	    detail::probe_kernel_map_info(kernel_map_id, info)) {
		_value_size = info.value_size;
		_max_entries = info.max_entries;
	}
	if (_value_size > 0)
		value_data.resize(_value_size);
}

void *array_map_kernel_user_impl::elem_lookup(const void *key)
{
	if (!has_kernel_map) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return nullptr;
		return &value_data[key_val * _value_size];
	}
	const auto *local = resolve_kernel_array(
		local_slot_, kernel_map_id, _value_size, _max_entries, nullptr);
	if (!local)
		return nullptr;
	SPDLOG_DEBUG("Run lookup of shared array map, key={:x}",
		      (uintptr_t)key);
	if (local->mmap_ptr) {
		const auto key_val = *static_cast<const uint32_t *>(key);
		SPDLOG_DEBUG("mmap handled, key={}", key_val);
		uint8_t *result = mmap_elem_ptr(*local, key);
		if (!result) {
			SPDLOG_DEBUG("Returned ENOENT");
			return nullptr;
		}
		SPDLOG_DEBUG("Returned value addr: {:x}", (uintptr_t)result);
		return result;
	}
	// fallback to read kernel maps
	if (local->value_size == 0 || value_data.size() < local->value_size ||
	    bpf_map_lookup_elem(local->map_fd, key, value_data.data()) < 0)
		return nullptr;
	return value_data.data();
}

long array_map_kernel_user_impl::elem_update(const void *key, const void *value,
					     uint64_t flags)
{
	if (!has_kernel_map) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return -ENOENT;
		std::copy((uint8_t *)value, (uint8_t *)value + _value_size,
			  &value_data[key_val * _value_size]);
		return 0;
	}
	int err = 0;
	const auto *local = resolve_kernel_array(
		local_slot_, kernel_map_id, _value_size, _max_entries, &err);
	if (!local)
		return err ? err : -EPERM;
	if (local->mmap_ptr) {
		uint8_t *dst = mmap_elem_ptr(*local, key);
		if (!dst)
			return -ENOENT;
		memcpy(dst, value, local->value_size);
		return 0;
	}
	// fallback to read kernel maps
	return bpf_map_update_elem(local->map_fd, key, value, flags);
}

long array_map_kernel_user_impl::elem_delete(const void *key)
{
	if (!has_kernel_map) {
		auto key_val = *(uint32_t *)key;
		if (key_val >= _max_entries)
			return -ENOENT;
		memset(&value_data[key_val * _value_size], 0, _value_size);
		return 0;
	}
	int err = 0;
	const auto *local = resolve_kernel_array(
		local_slot_, kernel_map_id, _value_size, _max_entries, &err);
	if (!local)
		return err ? err : -EPERM;
	if (local->mmap_ptr) {
		uint8_t *dst = mmap_elem_ptr(*local, key);
		if (!dst)
			return -ENOENT;
		memset(dst, 0, local->value_size);
		return 0;
	}
	// fallback to read kernel maps
	return bpf_map_delete_elem(local->map_fd, key);
}

int array_map_kernel_user_impl::map_get_next_key(const void *key,
						 void *next_key)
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

void *array_map_kernel_user_impl::get_raw_data() const
{
	if (has_kernel_map) {
		if (const auto *local = g_kernel_array_local.find(
			    local_slot_, static_cast<uint32_t>(kernel_map_id));
		    local && local->mmap_ptr)
			return local->mmap_ptr;
	}
	return (void *)value_data.data();
}

array_map_kernel_user_impl::~array_map_kernel_user_impl()
{
	g_kernel_array_local.evict(local_slot_, cleanup_kernel_array);
}

} // namespace bpftime
