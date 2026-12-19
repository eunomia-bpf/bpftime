/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_internal.h"
#include "linux/bpf.h"
#include <bpf_map/userspace/array_map.hpp>
#include <cerrno>
#include <cstring>
#include <spdlog/spdlog.h>
#include <unistd.h>
#if __linux__
#include <asm/unistd.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"

#ifndef offsetofend
#define offsetofend(TYPE, FIELD)                                               \
	(offsetof(TYPE, FIELD) + sizeof(((TYPE *)0)->FIELD))
#endif

#if __linux__
// Bypass libc's interposed syscall() symbol on x86_64/aarch64 so the call
// reaches the kernel; encoded userspace prog entries skip this path.
static long raw_bpf_syscall(long cmd, union bpf_attr *attr, unsigned long size)
{
#if defined(__x86_64__) || defined(__aarch64__)
#if defined(__x86_64__)
	long ret;
	__asm__ volatile("syscall"
			 : "=a"(ret)
			 : "a"((long)__NR_bpf), "D"(cmd), "S"(attr),
			   "d"((long)size)
			 : "rcx", "r11", "memory", "cc");
#else
	register long x8 __asm__("x8") = __NR_bpf;
	register long x0 __asm__("x0") = cmd;
	register long x1 __asm__("x1") = reinterpret_cast<long>(attr);
	register long x2 __asm__("x2") = (long)size;
	__asm__ volatile("svc #0"
			 : "=r"(x0)
			 : "r"(x8), "0"(x0), "r"(x1), "r"(x2)
			 : "memory", "cc");
	long ret = x0;
#endif
	return ret;
#else
	long ret = ::syscall(__NR_bpf, cmd, attr, size);
	return ret < 0 ? -(errno ? errno : EIO) : ret;
#endif
}

static int my_bpf_obj_get_info_by_fd(int bpf_fd, void *info, __u32 *info_len)
{
	const size_t attr_sz = offsetofend(union bpf_attr, info);
	union bpf_attr attr;
	memset(&attr, 0, attr_sz);
	attr.info.bpf_fd = bpf_fd;
	attr.info.info_len = *info_len;
	attr.info.info = (uintptr_t)info;
	int err = raw_bpf_syscall(BPF_OBJ_GET_INFO_BY_FD, &attr, attr_sz);
	if (!err)
		*info_len = attr.info.info_len;
	return err;
}

static int my_bpf_prog_get_fd_by_id(__u32 id)
{
	const size_t attr_sz = offsetofend(union bpf_attr, open_flags);
	union bpf_attr attr;
	memset(&attr, 0, attr_sz);
	attr.prog_id = id;
	// Retry transient EAGAIN at the kernel fd table.
	for (int attempts = 5; attempts > 0; --attempts) {
		long fd = raw_bpf_syscall(BPF_PROG_GET_FD_BY_ID, &attr, attr_sz);
		if (fd != -EAGAIN)
			return (int)fd;
	}
	return -EAGAIN;
}
#endif

namespace bpftime
{
// initial-exec TLS avoids __tls_get_addr under libc allocator locks.
static thread_local int32_t current_thread_lookup_val = 0;

void *array_map_impl::elem_lookup(const void *key, int *err_out)
{
	// Fast path: BPF_MAP_TYPE_ARRAY is the common case. The fd-backed and
	// per-cpu kinds below take their own slower dispatch.
	if (kind == array_map_kind::PLAIN) [[likely]]
		return bpftime_runtime_rs_array_lookup(data.data(), _value_size,
						       _max_entries, key);
	return elem_lookup_slow(key, err_out);
}

__attribute__((noinline)) void *
array_map_impl::elem_lookup_slow(const void *key, int *err_out)
{
	// Shared error exit: record the negative code when the caller asked
	// for one, then return a null element.
	auto fail = [&](int err) -> void * {
		if (err_out)
			*err_out = err;
		return nullptr;
	};
	if (kind == array_map_kind::PER_CPU)
		return bpftime_runtime_rs_percpu_lookup(
			data.data(), stride(), _max_entries, _slot_count, key,
			my_sched_getcpu(), err_out);
	int32_t k = *(const int32_t *)key;
	if (kind == array_map_kind::PERF_EVENT ||
	    kind == array_map_kind::PROG_ARRAY) {
		if (k < 0 || (size_t)k >= _max_entries)
			return fail(-EINVAL);
		int32_t *slot =
			bpftime_runtime_rs_i32_slot(data.data(), _max_entries, k);
		if (kind == array_map_kind::PERF_EVENT)
			return slot;
		int32_t value = *slot;
		if (value == INVALID_ENTRY)
			return fail(-ENOENT);
		if (is_userspace_prog_fd_entry(value)) {
			int fd = decode_userspace_prog_fd(value);
			if (!bpftime_is_prog_fd(fd))
				return fail(-ENOENT);
			current_thread_lookup_val = fd;
			return &current_thread_lookup_val;
		}
#if __linux__
		int fd = my_bpf_prog_get_fd_by_id(value);
		if (fd < 0) {
			SPDLOG_ERROR("Unable to retrieve prog fd of id {}", value);
			return fail(-ENOENT);
		}
		SPDLOG_DEBUG("prog array: fd of prog id {} is {}", value, fd);
		current_thread_lookup_val = fd;
		return &current_thread_lookup_val;
#else
		return fail(-ENOENT);
#endif
	}
	// Only MAP_OF_MAPS reaches this tail: PLAIN is the caller's fast path
	// and the per-cpu/fd kinds already returned.
	uint32_t key_val = *(const uint32_t *)key;
	if (key_val >= _max_entries)
		return nullptr;
	return (void *)((uint64_t) *bpftime_runtime_rs_i32_slot(
		data.data(), _max_entries, key_val));
}

void *array_map_impl::elem_lookup_on_cpu(const void *key, uint32_t cpu)
{
	// The explicit-CPU path bounds by the online CPU count.
	return bpftime_runtime_rs_percpu_lookup_bounded(
		data.data(), stride(), _max_entries, _slot_count, _ncpu, key, cpu);
}

void *array_map_impl::elem_lookup_userspace(const void *key)
{
	if (!key || *(const uint32_t *)key >= _max_entries)
		return nullptr;
	uint32_t key_val = *(const uint32_t *)key;
	if (kind == array_map_kind::MAP_OF_MAPS) {
		// Inner map fds never resolve to 0/1/2, so 0 means empty.
		int *stored =
			bpftime_runtime_rs_i32_slot(data.data(), _max_entries, key_val);
		return *stored == 0 ? nullptr : stored;
	}
	if (kind != array_map_kind::PER_CPU)
		return bpftime_runtime_rs_array_lookup(data.data(), _value_size,
						       _max_entries, key);
	// Userspace reads the first possible-CPU slice (cpu = 0).
	return bpftime_runtime_rs_percpu_lookup_bounded(
		data.data(), stride(), _max_entries, _slot_count, _slot_count, key, 0);
}

long array_map_impl::elem_update(const void *key, const void *value,
				 uint64_t flags)
{
	int32_t k = -1;
	if (kind == array_map_kind::PERF_EVENT ||
	    kind == array_map_kind::PROG_ARRAY) {
		k = *(const int32_t *)key;
		if (k < 0 || (size_t)k >= _max_entries)
			return -EINVAL;
	}
	if (kind == array_map_kind::PERF_EVENT) {
		bpftime_runtime_rs_i32_store_release(
			bpftime_runtime_rs_i32_slot(data.data(), _max_entries, k),
			*(const int32_t *)value);
		return 0;
	}
	if (kind == array_map_kind::PROG_ARRAY) {
		int32_t v = *(const int32_t *)value;
		int32_t *slot =
			bpftime_runtime_rs_i32_slot(data.data(), _max_entries, k);
		if (bpftime_is_prog_fd(v)) {
			bpftime_runtime_rs_i32_store_release(
				slot, encode_userspace_prog_fd(v));
			shm_holder.global_shared_memory.bump_async_prog_array_gen();
			SPDLOG_DEBUG(
				"prog array: update slot {} to bpftime prog fd {}",
				k, v);
			return 0;
		}
#if __linux__
		struct bpf_prog_info info = {};
		uint32_t len = sizeof(info);
		int err = my_bpf_obj_get_info_by_fd(v, &info, &len);
		if (err < 0) {
			SPDLOG_ERROR(
				"Unable to get info of fd {} when adding into prog array: {}",
				v, err);
			return err;
		}
		bpftime_runtime_rs_i32_store_release(slot, (int32_t)info.id);
		shm_holder.global_shared_memory.bump_async_prog_array_gen();
		SPDLOG_DEBUG("prog array: update slot {} to prog fd {}, id {}", k, v,
			     info.id);
		return 0;
#else
		return -EBADF;
#endif
	}
	if (kind == array_map_kind::PER_CPU)
		return bpftime_runtime_rs_percpu_update(
			data.data(), stride(), _max_entries, _slot_count, key, value,
			_value_size, flags, my_sched_getcpu());
	// Kernel bpf_fd_array_map_update_elem accepts BPF_ANY only.
	if (kind == array_map_kind::MAP_OF_MAPS && flags != 0)
		return -EINVAL;
	return bpftime_runtime_rs_array_update(data.data(), _value_size,
					       _max_entries, key, value, flags);
}

long array_map_impl::elem_update_userspace(const void *key, const void *value,
					   uint64_t flags)
{
	return bpftime_runtime_rs_percpu_update_userspace(
		data.data(), stride(), _max_entries, _slot_count, _ncpu, key,
		value, flags);
}

long array_map_impl::elem_delete(const void *key)
{
	int32_t k = *(const int32_t *)key;
	if (k < 0 || (size_t)k >= _max_entries)
		return -EINVAL;
	if (kind == array_map_kind::PERF_EVENT) {
		bpftime_runtime_rs_i32_store_release(
			bpftime_runtime_rs_i32_slot(data.data(), _max_entries, k),
			INVALID_ENTRY);
		return 0;
	}
	if (kind == array_map_kind::PROG_ARRAY) {
		bpftime_runtime_rs_i32_store_release(
			bpftime_runtime_rs_i32_slot(data.data(), _max_entries, k),
			INVALID_ENTRY);
		shm_holder.global_shared_memory.bump_async_prog_array_gen();
		return 0;
	}
	// Kernel tests say an element in an array map can't be deleted.
	return -EINVAL;
}

} // namespace bpftime
