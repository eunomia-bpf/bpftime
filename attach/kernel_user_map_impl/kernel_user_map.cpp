/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "spdlog/spdlog.h"
#include "bpftime_shm.hpp"
#include <bpf_map/shared/kernel_user_map.hpp>
#include "kernel_user_map_local.hpp"
#include "platform_utils.hpp"
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <sys/mman.h>
#include <unistd.h>
#include <cerrno>
#include <cstring>

namespace bpftime
{

namespace
{
constexpr size_t round_up(size_t x, size_t align) noexcept
{
	return (x + align - 1) / align * align;
}

int open_kernel_map_fd(int kernel_map_id) noexcept
{
	const int fd = bpf_map_get_fd_by_id(kernel_map_id);
	if (fd < 0)
		SPDLOG_ERROR("Failed to get fd for kernel map id {}: {}",
			     kernel_map_id, fd);
	return fd;
}

bool probe_kernel_map_info(int kernel_map_id,
			   bpf_map_info &info) noexcept
{
	if (kernel_map_id <= 0)
		return false;
	const int fd = bpf_map_get_fd_by_id(kernel_map_id);
	if (fd < 0)
		return false;
	unsigned int len = sizeof(info);
	const int rc = bpf_obj_get_info_by_fd(fd, &info, &len);
	close(fd);
	return rc == 0;
}

static std::atomic<int> fds[65536]{};

int resolve_kernel_map_fd(uint32_t slot, int kernel_map_id) noexcept
{
	if(slot>=std::size(fds))return -ENOSPC;
	int fd=fds[slot].load();
	if(fd)return fd-1;
	fd=open_kernel_map_fd(kernel_map_id);
	if(fd<0)return fd;
	int zero=0;
	if(!fds[slot].compare_exchange_strong(zero,fd+1)){close(fd);return zero-1;}
	return fd;
}

void evict_kernel_map_fd(uint32_t slot) noexcept
{
	if(slot<std::size(fds)){int fd=fds[slot].exchange(0);if(fd)close(fd-1);}
}

struct kernel_array_local {
	int map_fd;
	void *mmap_ptr;
	size_t mmap_sz;
	uint32_t value_size;
	uint32_t max_entries;
};
static kernel_array_local arrays[65536]{};
static std::atomic<int> array_ids[65536]{};

void cleanup_kernel_array(kernel_array_local &e) noexcept
{
	if (e.mmap_ptr && e.mmap_sz > 0) {
		munmap(e.mmap_ptr, e.mmap_sz);
		e.mmap_ptr = nullptr;
		e.mmap_sz = 0;
	}
	detail::close_local_fd(e.map_fd);
}

const kernel_array_local *resolve_kernel_array(uint32_t slot, int km_id,
					       uint32_t vs, uint32_t me,
					       int *err_out) noexcept
{
	if(slot>=std::size(arrays)){*err_out=-ENOSPC;return nullptr;}
	auto &id=array_ids[slot];int old=id.load();
	if(old==km_id)return &arrays[slot];
	if(old<0||!id.compare_exchange_strong(old,-1)){*err_out=-EBUSY;return nullptr;}
	if(old>0)cleanup_kernel_array(arrays[slot]);
	auto initialize=[&](kernel_array_local &out) noexcept -> int {
			const int fd = open_kernel_map_fd(km_id);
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
			const size_t sz = round_up(
				round_up(static_cast<size_t>(out.value_size),
					 8) *
					out.max_entries,
				static_cast<size_t>(
					sysconf(_SC_PAGE_SIZE)));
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
		};
 int rc=initialize(arrays[slot]);id.store(rc<0?0:km_id);
 if(rc<0){*err_out=rc;return nullptr;}return &arrays[slot];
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
				       round_up(local.value_size, 8) :
		       nullptr;
}
} // namespace

kernel_user_map_impl::kernel_user_map_impl(
	uint32_t local_slot, bpf_map_type type,
	int km_id, uint32_t vs, uint32_t me)
	: map_type(type), 
	  value_size(vs), max_entries(me), kernel_map_id(km_id),
	  local_slot_(local_slot)
{
	const bool array =
		map_type == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY;
	const bool percpu = map_type ==
			    bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY;
	if (array && km_id <= 0) {
		bytes=static_cast<size_t>(value_size) *
				  max_entries;
		return;
	}
	if (percpu) {
		// libbpf counts possible CPUs, which can exceed sysconf.
		const int n = libbpf_num_possible_cpus();
		ncpu = n > 0 ? n : bpftime_possible_cpus();
	}
	bpf_map_info info{};
	// Hash and per-cpu maps always read the kernel value size. A
	// kernel-user array only probes when a dimension is unknown, matching
	// the old array_map_kernel_user_impl cold path and skipping the bpf()
	// round trip for fully-specified mmapable arrays.
	const bool probe_info = !array || vs == 0 || me == 0;
	if (probe_info && probe_kernel_map_info(kernel_map_id, info)) {
		value_size = info.value_size;
		if (array)
			max_entries = info.max_entries;
	}
	if (percpu && ncpu > 0)
		bytes=round_up(value_size, 8) *
				  static_cast<size_t>(ncpu);
	else if (value_size > 0)
		bytes=value_size;
}

uint8_t *
kernel_user_map_impl::local_array_ptr(const void *key) noexcept
{
	const auto k = *static_cast<const uint32_t *>(key);
	return k < max_entries ?
		       &data()[static_cast<size_t>(k) * value_size] :
		       nullptr;
}

void *kernel_user_map_impl::elem_lookup(const void *key)
{
	if (map_type == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY) {
		if (kernel_map_id <= 0)
			return local_array_ptr(key);
		const auto *local = resolve_kernel_array(
			local_slot_, kernel_map_id, value_size, max_entries,
			nullptr);
		if (!local)
			return nullptr;
		if (local->mmap_ptr)
			return mmap_elem_ptr(*local, key);
		// Fallback to kernel map syscalls.
		if (local->value_size == 0 ||
		    bytes < local->value_size ||
		    bpf_map_lookup_elem(local->map_fd, key,
					data()) < 0)
			return nullptr;
		return data();
	}
	const bool percpu = map_type ==
			    bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY;
	const size_t need = percpu ?
				   round_up(value_size, 8) *
					   static_cast<size_t>(ncpu) :
				   value_size;
	if (value_size == 0 || (percpu && ncpu <= 0) ||
	    bytes < need)
		return nullptr;
	const int fd =
		resolve_kernel_map_fd(local_slot_, kernel_map_id);
	if (fd < 0 || bpf_map_lookup_elem(fd, key, data()) < 0)
		return nullptr;
	return data();
}

kernel_user_map_impl::array_target
kernel_user_map_impl::resolve_array_target(const void *key)
{
	int err = 0;
	const auto *local = resolve_kernel_array(
		local_slot_, kernel_map_id, value_size, max_entries, &err);
	if (!local)
		return { .err = err ? err : -EPERM };
	if (local->mmap_ptr) {
		uint8_t *dst = mmap_elem_ptr(*local, key);
		return { .elem = dst,
			 .elem_size = local->value_size,
			 .err = dst ? 0 : -ENOENT };
	}
	// Fallback to kernel map syscalls.
	return { .fd = local->map_fd };
}

long kernel_user_map_impl::elem_update(const void *key, const void *value,
				       uint64_t flags)
{
	if (map_type != bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY) {
		const int fd = resolve_kernel_map_fd(local_slot_,
						    kernel_map_id);
		return fd < 0 ? fd :
				bpf_map_update_elem(fd, key, value, flags);
	}
	if (kernel_map_id <= 0) {
		uint8_t *dst = local_array_ptr(key);
		if (!dst)
			return -ENOENT;
		memcpy(dst, value, value_size);
		return 0;
	}
	const auto t = resolve_array_target(key);
	if (t.err)
		return t.err;
	if (t.elem) {
		memcpy(t.elem, value, t.elem_size);
		return 0;
	}
	return bpf_map_update_elem(t.fd, key, value, flags);
}

long kernel_user_map_impl::elem_delete(const void *key)
{
	if (map_type != bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY) {
		const int fd = resolve_kernel_map_fd(local_slot_,
						    kernel_map_id);
		return fd < 0 ? fd : bpf_map_delete_elem(fd, key);
	}
	if (kernel_map_id <= 0) {
		uint8_t *dst = local_array_ptr(key);
		if (!dst)
			return -ENOENT;
		memset(dst, 0, value_size);
		return 0;
	}
	const auto t = resolve_array_target(key);
	if (t.err)
		return t.err;
	if (t.elem) {
		memset(t.elem, 0, t.elem_size);
		return 0;
	}
	return bpf_map_delete_elem(t.fd, key);
}

int kernel_user_map_impl::map_get_next_key(const void *key, void *next_key)
{
	if (map_type != bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY) {
		const int fd =
			resolve_kernel_map_fd(local_slot_,
						      kernel_map_id);
		return fd < 0 ? fd :
				bpf_map_get_next_key(fd, key, next_key);
	}
	// Dense array walk: a missing or out-of-range key restarts at 0,
	// and only the last index reports -ENOENT.
	if (key == nullptr || *static_cast<const uint32_t *>(key) >=
				      max_entries) {
		*static_cast<uint32_t *>(next_key) = 0;
		return 0;
	}
	const uint32_t k = *static_cast<const uint32_t *>(key);
	if (k == max_entries - 1)
		return -ENOENT;
	*static_cast<uint32_t *>(next_key) = k + 1;
	return 0;
}

kernel_user_map_impl::~kernel_user_map_impl()
{
	if (map_type == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY)
		{if(local_slot_<std::size(arrays)&&array_ids[local_slot_].exchange(0)>0)cleanup_kernel_array(arrays[local_slot_]);}
	else
		evict_kernel_map_fd(local_slot_);
}

} // namespace bpftime
