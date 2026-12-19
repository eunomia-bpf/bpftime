/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _ARRAY_MAP_HPP
#define _ARRAY_MAP_HPP
#include <bpf_map/map_common_def.hpp>
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <bpftime_runtime_rs.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include "bpftime_shm.hpp"

#if __linux__
// Only the syscall-number macro is needed; including the full linux/bpf.h here
// would leak the global C enum bpf_map_type into every user of this header.
#include <asm/unistd.h>
#include <unistd.h>
#endif

namespace bpftime
{

using i32_vec_allocator = boost::interprocess::allocator<
	int32_t, boost::interprocess::managed_shared_memory::segment_manager>;
using i32_vec = boost::interprocess::vector<int32_t, i32_vec_allocator>;

// BPF_MAP_TYPE_ARRAY: dense flat byte array. All element math and flag
// validation live in the panic-free no_std Rust core; this class only owns the
// preallocated shared-memory backing.
class array_map_impl {
    protected:
	bytes_vec data;
	uint32_t _value_size = 0;
	uint32_t _max_entries = 0;

    public:
	const static bool should_lock = false;
	// Prog-array entry encoding shared with prog_array_map_impl. An entry
	// of -1 is empty; userspace prog fds are stored as negative values below
	// -1 so they never collide with a kernel prog id.
	static constexpr int32_t INVALID_ENTRY = -1;
	static constexpr bool is_userspace_prog_fd_entry(int32_t v) noexcept
	{
		return v < INVALID_ENTRY;
	}
	static constexpr int decode_userspace_prog_fd(int32_t v) noexcept
	{
		return -v - 2;
	}
	array_map_impl(boost::interprocess::managed_shared_memory &memory,
		       uint32_t value_size, uint32_t max_entries)
		: data((size_t)bpftime_runtime_rs_array_required_bytes(
			       value_size, max_entries),
		       memory.get_segment_manager())
	{
		_value_size = value_size;
		_max_entries = max_entries;
	}

	void *elem_lookup(const void *key)
	{
		return bpftime_runtime_rs_array_lookup(data.data(), _value_size,
						    _max_entries, key);
	}

	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		return (long)bpftime_runtime_rs_array_update(
			data.data(), _value_size, _max_entries, key, value,
			flags);
	}

	long elem_delete(const void *key)
	{
		(void)key;
		// Kernel tests: an element in an array map can't be deleted.
		return -EINVAL;
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		return bpftime_runtime_rs_array_next_key(_max_entries, key,
						      next_key);
	}

	void *get_raw_data() const
	{
		return (void *)data.data();
	}
	friend class stack_trace_map_impl;
};

// BPF_MAP_TYPE_PERCPU_ARRAY: one 8-byte-strided slot per possible CPU (with
// room for leased vCPU slots), layout identical to the bpf syscall.
class per_cpu_array_map_impl {
	bytes_vec data;
	int ncpu;
	int slot_count;
	uint32_t value_size;
	uint32_t max_ent;
	uint32_t stride() const
	{
		return (uint32_t)bpftime_runtime_rs_percpu_stride(value_size);
	}

    public:
	const static bool should_lock = false;

	per_cpu_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t value_size, uint32_t max_entries, uint32_t ncpu,
		uint32_t slots = 0)
		: data(memory.get_segment_manager()), ncpu((int)ncpu),
		  slot_count((int)(slots > ncpu ? slots : ncpu)),
		  value_size(value_size), max_ent(max_entries)
	{
		data.resize((size_t)bpftime_runtime_rs_percpu_required_bytes(
			max_entries, (uint32_t)slot_count, stride()));
	}
	per_cpu_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t value_size, uint32_t max_entries)
		: per_cpu_array_map_impl(memory, value_size, max_entries,
					 bpftime_possible_cpus(),
					 bpftime_vcpu_slot_count())
	{
	}

	void *elem_lookup(const void *key, int *err_out = nullptr)
	{
		return ensure_on_current_cpu<void *>([&](int cpu) -> void * {
			return bpftime_runtime_rs_percpu_lookup(
				data.data(), stride(), max_ent,
				(uint32_t)slot_count, key, cpu, err_out);
		});
	}

	void *elem_lookup_on_cpu(const void *key, uint32_t cpu)
	{
		return bpftime_runtime_rs_percpu_lookup_on_cpu(
			data.data(), stride(), max_ent, (uint32_t)ncpu,
			(uint32_t)slot_count, key, cpu);
	}

	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		return ensure_on_current_cpu<long>([&](int cpu) -> long {
			return (long)bpftime_runtime_rs_percpu_update(
				data.data(), stride(), max_ent,
				(uint32_t)slot_count, key, value, value_size,
				flags, cpu);
		});
	}

	long elem_delete(const void *key)
	{
		(void)key;
		return -EINVAL;
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		return bpftime_runtime_rs_percpu_next_key(max_ent, key,
						       next_key);
	}

	void *elem_lookup_userspace(const void *key)
	{
		return bpftime_runtime_rs_percpu_lookup_userspace(
			data.data(), stride(), max_ent, (uint32_t)slot_count,
			key);
	}

	long elem_update_userspace(const void *key, const void *value,
				   uint64_t flags)
	{
		return (long)bpftime_runtime_rs_percpu_update_userspace(
			data.data(), stride(), max_ent, (uint32_t)slot_count,
			(uint32_t)ncpu, key, value, flags);
	}

	long elem_delete_userspace(const void *key)
	{
		(void)key;
		return -EINVAL;
	}

	int getncpu() const
	{
		return ncpu;
	}
};

#if __linux__
// Issue the bpf syscall directly instead of libc's syscall(): the bpftime
// syscall server interposes that symbol, so a plain ::syscall() would re-enter
// emulation instead of reaching the kernel.
static inline long raw_bpf_syscall(long cmd, void *attr, unsigned long size)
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
#endif

#if __linux__
namespace prog_array_uapi
{
// Stable UAPI command numbers (include/uapi/linux/bpf.h: enum bpf_cmd).
constexpr long CMD_PROG_GET_FD_BY_ID = 13;
constexpr long CMD_OBJ_GET_INFO_BY_FD = 15;

// First 16 bytes of union bpf_attr. Both commands used here touch only this
// prefix: prog_id/bpf_fd lives at offset 0, info_len at 4, the info pointer
// at 8. A local POD keeps the kernel UAPI enum out of this public header.
struct attr_prefix {
	uint32_t fd_or_id;
	uint32_t info_len;
	uintptr_t info_ptr;
};

// First two words of struct bpf_prog_info: type at offset 0, id at offset 4.
struct prog_info_prefix {
	uint32_t type;
	uint32_t id;
};
} // namespace prog_array_uapi

static inline int prog_array_obj_get_info_by_fd(
	int bpf_fd, prog_array_uapi::prog_info_prefix *info,
	uint32_t *info_len)
{
	prog_array_uapi::attr_prefix attr = {};
	attr.fd_or_id = (uint32_t)bpf_fd;
	attr.info_len = *info_len;
	attr.info_ptr = (uintptr_t)info;
	int err = (int)raw_bpf_syscall(
		prog_array_uapi::CMD_OBJ_GET_INFO_BY_FD, &attr, sizeof(attr));
	if (!err)
		*info_len = attr.info_len;
	return err;
}

static inline int prog_array_get_fd_by_id(uint32_t id)
{
	prog_array_uapi::attr_prefix attr = {};
	attr.fd_or_id = id;
	int attempts = 5;
	long fd;
	do {
		fd = raw_bpf_syscall(prog_array_uapi::CMD_PROG_GET_FD_BY_ID,
				     &attr, sizeof(attr));
	} while (fd == -EAGAIN && --attempts > 0);
	return (int)fd;
}
#endif

// BPF_MAP_TYPE_PROG_ARRAY: dense four-byte program id/fd slots, invalid = -1.
// Kernel programs are stored by id; bpftime programs use encoded fake fds
// because their handlers live in bpftime shared memory.
class prog_array_map_impl {
    private:
	i32_vec data;
	inline static thread_local int32_t current_thread_lookup_val = 0;

    public:
	const static bool should_lock = false;
	static constexpr int32_t INVALID_ENTRY = -1;

	prog_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t key_size, uint32_t value_size,
		uint32_t max_entries)
		: data(max_entries, INVALID_ENTRY,
		       memory.get_segment_manager())
	{
		(void)key_size;
		(void)value_size;
	}

	static constexpr bool is_userspace_prog_fd_entry(int32_t v) noexcept
	{
		return v < INVALID_ENTRY;
	}
	static constexpr int decode_userspace_prog_fd(int32_t v) noexcept
	{
		return -v - 2;
	}
	static constexpr int encode_userspace_prog_fd(int fd) noexcept
	{
		return -fd - 2;
	}

	const i32_vec &entries() const noexcept
	{
		return data;
	}

	// Count and indexed read used by the async tail-call audit, which walks
	// every prog-array slot without mutating it.
	size_t prog_entry_count() const noexcept
	{
		return data.size();
	}
	int32_t prog_entry_at(size_t index) const
	{
		return data[index];
	}

	void *elem_lookup(const void *key, int *err_out = nullptr)
	{
		auto fail = [&](int code) -> void * {
			if (err_out)
				*err_out = code;
			return nullptr;
		};
		int32_t k = *(const int32_t *)key;
		int32_t *slot = bpftime_runtime_rs_i32_slot(
			(void *)data.data(), (uint32_t)data.size(), (int64_t)k);
		if (slot == nullptr)
			return fail(-EINVAL);
		int32_t value = bpftime_runtime_rs_i32_load_relaxed(slot);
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
		int fd = prog_array_get_fd_by_id((uint32_t)value);
		if (fd < 0)
			return fail(-ENOENT);
		current_thread_lookup_val = fd;
		return &current_thread_lookup_val;
#else
		return fail(-ENOENT);
#endif
	}

	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		(void)flags;
		int32_t k = *(const int32_t *)key;
		int32_t *slot = bpftime_runtime_rs_i32_slot(
			(void *)data.data(), (uint32_t)data.size(), (int64_t)k);
		if (slot == nullptr)
			return -EINVAL;
		int32_t v = *(const int32_t *)value;
		if (bpftime_is_prog_fd(v)) {
			bpftime_runtime_rs_i32_store_release(
				slot, encode_userspace_prog_fd(v));
			bpftime_bump_prog_array_gen();
			return 0;
		}
#if __linux__
		prog_array_uapi::prog_info_prefix info = {};
		uint32_t len = sizeof(info);
		int err = prog_array_obj_get_info_by_fd(v, &info, &len);
		if (err < 0)
			return err;
		bpftime_runtime_rs_i32_store_release(slot, (int32_t)info.id);
		bpftime_bump_prog_array_gen();
		return 0;
#else
		(void)slot;
		return -EBADF;
#endif
	}

	long elem_delete(const void *key)
	{
		int32_t k = *(const int32_t *)key;
		int32_t *slot = bpftime_runtime_rs_i32_slot(
			(void *)data.data(), (uint32_t)data.size(), (int64_t)k);
		if (slot == nullptr)
			return -EINVAL;
		bpftime_runtime_rs_i32_store_release(slot, INVALID_ENTRY);
		bpftime_bump_prog_array_gen();
		return 0;
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		return bpftime_runtime_rs_i32_next_key((uint32_t)data.size(),
						    key, next_key);
	}
};

// BPF_MAP_TYPE_PERF_EVENT_ARRAY: dense four-byte fd slots, invalid = -1.
// Stores are release-order atomics so producers never publish a torn fd.
class perf_event_array_map_impl {
    private:
	i32_vec data;

    public:
	const static bool should_lock = false;
	perf_event_array_map_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t key_size, uint32_t value_size,
		uint32_t max_entries)
		: data(max_entries, -1, memory.get_segment_manager())
	{
		(void)key_size;
		(void)value_size;
	}

	void *elem_lookup(const void *key, int *err_out = nullptr)
	{
		(void)err_out;
		int32_t k = *(const int32_t *)key;
		return bpftime_runtime_rs_i32_slot((void *)data.data(),
						(uint32_t)data.size(),
						(int64_t)k);
	}

	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		(void)flags;
		int32_t k = *(const int32_t *)key;
		int32_t *slot = bpftime_runtime_rs_i32_slot(
			(void *)data.data(), (uint32_t)data.size(), (int64_t)k);
		if (slot == nullptr)
			return -EINVAL;
		bpftime_runtime_rs_i32_store_release(slot,
						  *(const int32_t *)value);
		return 0;
	}

	long elem_delete(const void *key)
	{
		int32_t k = *(const int32_t *)key;
		int32_t *slot = bpftime_runtime_rs_i32_slot(
			(void *)data.data(), (uint32_t)data.size(), (int64_t)k);
		if (slot == nullptr)
			return -EINVAL;
		bpftime_runtime_rs_i32_store_release(slot, -1);
		return 0;
	}

	int map_get_next_key(const void *key, void *next_key)
	{
		return bpftime_runtime_rs_i32_next_key((uint32_t)data.size(),
						    key, next_key);
	}
};

// BPF_MAP_TYPE_ARRAY_OF_MAPS: a four-byte array whose values are inner map
// fds; a zero slot means "no inner map" (kernel ENOENT semantics).
class array_map_of_maps_impl : public array_map_impl {
    public:
	array_map_of_maps_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t max_entries)
		: array_map_impl(memory, sizeof(int), max_entries)
	{
	}
	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		// Kernel bpf_fd_array_map_update_elem accepts BPF_ANY only.
		if (flags != 0)
			return -EINVAL;
		return array_map_impl::elem_update(key, value, flags);
	}
	void *elem_lookup(const void *key)
	{
		auto *stored =
			static_cast<int *>(array_map_impl::elem_lookup(key));
		if (stored == nullptr)
			return nullptr;
		return (void *)((uint64_t)*(int32_t *)stored);
	}
	void *elem_lookup_userspace(const void *key)
	{
		auto *stored =
			static_cast<int *>(array_map_impl::elem_lookup(key));
		if (stored == nullptr || *stored == 0)
			return nullptr;
		return stored;
	}
};

// BPF_MAP_TYPE_HASH_OF_MAPS: four-byte inner map ids over the preallocated
// hash map; lock-free lookups, no Boost node allocation, no map_lock.
class hash_map_of_maps_impl {
	bpftime_hash_map map_impl;

    public:
	static constexpr bool should_lock = false;
	hash_map_of_maps_impl(
		boost::interprocess::managed_shared_memory &memory,
		uint32_t key_size, uint32_t max_entries, uint32_t /*flags*/)
		: map_impl(memory, max_entries, key_size, sizeof(int))
	{
	}

	void *elem_lookup(const void *key)
	{
		int map_id = 0;
		if (!map_impl.elem_lookup_copy(key, &map_id))
			return nullptr;
		return (void *)((uint64_t)map_id);
	}
	void *elem_lookup_userspace(const void *key)
	{
		static thread_local int snapshot;
		if (!map_impl.elem_lookup_copy(key, &snapshot) ||
		    snapshot == 0)
			return nullptr;
		return &snapshot;
	}
	long elem_update(const void *key, const void *value, uint64_t flags)
	{
		if (flags > 2 /* BPF_EXIST */)
			return -EINVAL;
		return map_impl.upsert(key, value, flags, true, 0,
				       sizeof(int));
	}
	long elem_delete(const void *key)
	{
		return map_impl.erase(key, nullptr, true);
	}
	int map_get_next_key(const void *key, void *next_key)
	{
		return map_impl.map_get_next_key(key, next_key);
	}
};

} // namespace bpftime
#endif
