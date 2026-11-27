/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _MAP_HANDLER
#define _MAP_HANDLER

#include "bpf_map/userspace/array_map.hpp"
#include "bpf_map/userspace/prog_array.hpp"
#include "bpf_map/userspace/ringbuf_map.hpp"
#include "bpf_map/userspace/stack_trace_map.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "spdlog/spdlog.h"
#include <atomic>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/containers/string.hpp>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
#include <optional>
#include <unistd.h>
#include <bpf_map/shared/perf_event_array_kernel_user.hpp>
#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
#include "bpf_map/gpu/nv_gpu_ringbuf_map.hpp"
#endif

namespace bpftime
{
template <bool Lru> class basic_hash_map_impl;
using char_allocator = boost::interprocess::allocator<
	char, boost::interprocess::managed_shared_memory::segment_manager>;

using boost_shm_string =
	boost::interprocess::basic_string<char, std::char_traits<char>,
					  char_allocator>;

// bpf map handler
// all map data will be put on shared memory, so it can be accessed by
// different processes
class bpf_map_handler {
    public:
	bpf_map_attr attr;
	using general_map_impl_ptr = boost::interprocess::offset_ptr<void>;
	using map_refcount_t = std::atomic_uint32_t;
	using map_refcount_ptr = boost::interprocess::offset_ptr<map_refcount_t>;
	using shared_map_lock_ptr =
		boost::interprocess::offset_ptr<robust_shm_mutex>;
	bpf_map_type type;
	boost_shm_string name;
	bpf_map_handler(int id, const char *name,
			boost::interprocess::managed_shared_memory &mem,
			bpf_map_attr attr)
		: bpf_map_handler(id, attr.type, attr.key_size, attr.value_size,
				  attr.max_ents, attr.flags, name, mem)
	{
		this->id = id;
		this->attr = attr;
	}
	bpf_map_handler(int id, int type, uint32_t key_size,
			uint32_t value_size, uint32_t max_ents, uint64_t flags,
			const char *name,
			boost::interprocess::managed_shared_memory &mem)
		: type((bpf_map_type)type),
		  name(char_allocator(mem.get_segment_manager())),
		  map_impl_ptr(nullptr), max_entries(max_ents), flags(flags),
		  key_size(key_size), value_size(value_size)

	{
		SPDLOG_DEBUG("Create map with type {}", type);
		this->id = id;
		this->name = name;
	}
	bpf_map_handler(const bpf_map_handler &) = delete;
	bpf_map_handler(bpf_map_handler &&other) noexcept
		: attr(other.attr), type(other.type),
		  name(std::move(other.name)), id(other.id),
		  map_lock_ptr(other.map_lock_ptr),
		  map_impl_ptr(other.map_impl_ptr),
		  map_refcnt_ptr(other.map_refcnt_ptr),
		  max_entries(other.max_entries), flags(other.flags),
		  key_size(other.key_size), value_size(other.value_size)
	{
		other.map_impl_ptr = nullptr;
		other.map_refcnt_ptr = nullptr;
		other.map_lock_ptr = nullptr;
	}
	bpf_map_handler &operator=(const bpf_map_handler &) = delete;
	bpf_map_handler &operator=(bpf_map_handler &&other) noexcept
	{
		if (this == &other)
			return *this;
		attr = other.attr;
		type = other.type;
		name = std::move(other.name);
		id = other.id;
		map_impl_ptr = other.map_impl_ptr;
		map_refcnt_ptr = other.map_refcnt_ptr;
		map_lock_ptr = other.map_lock_ptr;
		max_entries = other.max_entries;
		flags = other.flags;
		key_size = other.key_size;
		value_size = other.value_size;
		other.map_impl_ptr = nullptr;
		other.map_refcnt_ptr = nullptr;
		other.map_lock_ptr = nullptr;
		return *this;
	}
	~bpf_map_handler()
	{
		// since we cannot free here because memory allocator pointer
		// cannot be held between process, we will free the internal map
		// in the handler_manager.
		if (map_impl_ptr.get() != nullptr) {
			SPDLOG_CRITICAL(
				"Map impl of id {} is not freed when the map was being destroyed. This should not happen",
				id);
		}
	}
	//  * BPF_MAP_LOOKUP_ELEM
	// *	Description
	// *		Look up an element with a given *key* in the map
	// * 		referred to by the file descriptor *map_fd*.
	// *
	// *		The *flags* argument may be specified as one of the
	// *		following:
	// *
	// *		**BPF_F_LOCK**
	// *			Look up the value of a spin-locked map without
	// *			returning the lock. This must be specified if
	// * 			the elements contain a spinlock.
	// *
	// *	Return
	// *		Returns zero on success. On error, -1 is returned and
	// *  		*errno* is set appropriately.
	// *
	const void *map_lookup_elem(const void *key,
				    bool from_syscall = false) const;
	// * BPF_MAP_UPDATE_ELEM
	// *	Description
	// *		Create or update an element (key/value pair) in a
	// specified map.
	// *
	// *		The *flags* argument should be specified as one of the
	// *		following:
	// *
	// *		**BPF_ANY**
	// *			Create a new element or update an existing
	// element. *		**BPF_NOEXIST** *			Create a
	// new element only if it did not exist. *		**BPF_EXIST** *
	// Update an existing element. *		**BPF_F_LOCK** *
	// Update a spin_lock-ed map element.
	// *
	// *	Return
	// *		Returns zero on success. On error, -1 is returned and
	// *errno* *		is set appropriately.
	// *
	// *		May set *errno* to **EINVAL**, **EPERM**, **ENOMEM**,
	// *		**E2BIG**, **EEXIST**, or **ENOENT**.
	// *
	// *		**E2BIG**
	// *			The number of elements in the map reached the
	// *			*max_entries* limit specified at map creation
	// time. *		**EEXIST** *			If *flags*
	// specifies **BPF_NOEXIST** and the element *			with
	// *key* already exists in the map. *		**ENOENT** *
	// If *flags* specifies **BPF_EXIST** and the element with *
	// *key* does not exist in the map.
	// *
	long map_update_elem(const void *key, const void *value, uint64_t flags,
			     bool from_syscall = false) const;
	// * BPF_MAP_DELETE_ELEM
	// *	Description
	// *		Look up and delete an element by key in a specified map.
	// *
	// *	Return
	// *		Returns zero on success. On error, -1 is returned and
	// *errno* *		is set appropriately.
	long map_delete_elem(const void *key, bool from_syscall = false) const;
	// * BPF_MAP_GET_NEXT_KEY
	// *	Description
	// *		Look up an element by key in a specified map and return
	// *		the key of the next element. Can be used to iterate over
	// *		all elements in the map.
	// *
	// *	Return
	// *		Returns zero on success. On error, -1 is returned and
	// *		*errno* is set appropriately.
	// *
	// *		The following cases can be used to iterate over all
	// *		elements of the map:
	// *
	// *		* If *key* is not found, the operation returns zero and
	// *		sets the *next_key* pointer to the key of the first
	// *		element.  If *key* is found, the operation returns zero
	// *		and sets the *next_key* pointer to the key of the
	// *		next element. * If *key* is the last element, returns
	// *		-1 and *errno* is set to **ENOENT**.
	// *
	// *		May set *errno* to **ENOMEM**, **EFAULT**, **EPERM**, or
	// *		**EINVAL** on error.
	// *
	int bpf_map_get_next_key(const void *key, void *next_key,
				 bool from_syscall = false) const;
	void map_free(boost::interprocess::managed_shared_memory &memory) const;
	int map_init(boost::interprocess::managed_shared_memory &memory);
	uint32_t get_userspace_value_size() const;
	std::optional<ringbuf_map_impl *> try_get_ringbuf_map_impl() const;
	std::optional<array_map_impl *> try_get_array_map_impl() const;
	std::shared_ptr<basic_hash_map_impl<false>> retain_hash_map(
		boost::interprocess::managed_shared_memory &memory) const;
	std::shared_ptr<array_map_impl> retain_array_map(
		boost::interprocess::managed_shared_memory &memory) const;
	std::optional<perf_event_array_kernel_user_impl *>
	try_get_shared_perf_event_array_map_impl() const;

	std::optional<stack_trace_map_impl *>
	try_get_stack_trace_map_impl() const;
	robust_shm_mutex &get_map_lock() const
	{
		// Dup'd handlers share one SHM lock so descriptors referencing
		// the same map impl serialize on the same mutex instance.
		return map_lock_ptr.get() != nullptr ? *map_lock_ptr :
						       fallback_map_lock;
	}
	bool has_map_impl() const
	{
		return map_impl_ptr.get() != nullptr;
	}
	bool can_share_map_impl() const
	{
		return map_impl_ptr.get() != nullptr &&
		       map_refcnt_ptr.get() != nullptr;
	}
	void share_map_impl_from(const bpf_map_handler &other)
	{
		map_impl_ptr = other.map_impl_ptr;
		map_refcnt_ptr = other.map_refcnt_ptr;
		map_lock_ptr = other.map_lock_ptr;
	}
	void inc_map_refcount() const
	{
		if (map_refcnt_ptr.get() != nullptr) {
			map_refcnt_ptr->fetch_add(1,
						  std::memory_order_relaxed);
		}
	}

	// Queue/stack map helper functions for push/pop/peek operations
	long map_push_elem(const void *value, uint64_t flags,
			   bool from_syscall = false) const;

	long map_pop_elem(void *value, bool from_syscall = false) const;
	// BPF_MAP_LOOKUP_AND_DELETE_ELEM: keyed for the hash/LRU/stack-trace
	// backends, keyless pop for queue/stack, matching the kernel's map-type
	// dispatch in kernel/bpf/syscall.c:map_lookup_and_delete_elem.
	long map_lookup_and_delete_elem(const void *key, void *value,
					 bool from_syscall = false) const;

	long map_peek_elem(void *value, bool from_syscall = false) const;

#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
	std::optional<nv_gpu_ringbuf_map_impl *>
	try_get_nv_gpu_ringbuf_map_impl() const;
#endif
    private:
	int id = 0;
	mutable robust_shm_mutex fallback_map_lock;
	// SHM lock shared with dup'd handlers; null before init/after free,
	// when get_map_lock() falls back to the embedded member.
	mutable shared_map_lock_ptr map_lock_ptr = nullptr;
	// The underlying data structure of the map
	mutable general_map_impl_ptr map_impl_ptr;
	template <typename T>
	std::shared_ptr<T> retain_impl(boost::interprocess::managed_shared_memory &memory, T *ptr) const;
	mutable map_refcount_ptr map_refcnt_ptr = nullptr;
	uint32_t max_entries = 0;
	uint64_t flags = 0;
	uint32_t key_size = 0;
	uint32_t value_size = 0;

    public:
	uint32_t get_key_size() const
	{
		return key_size;
	}
	uint32_t get_value_size() const;
	uint32_t get_max_entries() const
	{
		return max_entries;
	}

	void *get_gpu_map_extra_buffer() const;
	uint64_t get_gpu_map_max_thread_count() const;
	const prog_array_map_impl *try_get_prog_array_impl() const noexcept
	{
		if (type != bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY)
			return nullptr;
		return static_cast<const prog_array_map_impl *>(
			map_impl_ptr.get());
	}
};

} // namespace bpftime
#endif
