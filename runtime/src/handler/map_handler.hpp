/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _MAP_HANDLER
#define _MAP_HANDLER

#include "bpf_map/map_common_def.hpp"
#include <bpftime_runtime_rs.h>
#include "bpftime_shm.hpp"
#include "bpftime_shm_safe.hpp"
#include "robust_shm_mutex.hpp"
#include "spdlog/spdlog.h"
#include <atomic>
#include <boost/interprocess/offset_ptr.hpp>
#include <memory>
#include <optional>

namespace bpftime
{
using boost::interprocess::managed_shared_memory;
using boost::interprocess::offset_ptr;

// Fixed SHM allocations. Only relative pointers survive across mappings.
enum class array_map_kind : uint8_t {
	PLAIN,
	PER_CPU,
	PERF_EVENT,
	PROG_ARRAY,
	MAP_OF_MAPS,
};

struct array_map_impl {
	offset_ptr<shm_init_ctx::segment_manager_t> owner;
	offset_ptr<uint8_t> data;
	array_map_kind kind;
	uint32_t value_size, max_entries, ncpu, slots;

	array_map_impl(managed_shared_memory &, array_map_kind, uint32_t size,
		       uint32_t entries, uint32_t cpus = 0, uint32_t slots = 0);
	array_map_impl(const array_map_impl &) = delete;
	array_map_impl &operator=(const array_map_impl &) = delete;
	~array_map_impl()
	{
		if (data)
			owner->deallocate(data.get());
	}

	void *elem_lookup(const void *key, int *err = nullptr,
			  bool from_syscall = false);
	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = false);
	long elem_delete(const void *key);
	void *get_raw_data() const
	{
		return data.get();
	}

	// Prog-array inspection by the tail-call chain validator.
	static constexpr int32_t INVALID_ENTRY = -1;
	static bool is_userspace_prog_fd_entry(int32_t v)
	{
		return v < INVALID_ENTRY;
	}
	static int decode_userspace_prog_fd(int32_t v)
	{
		return -v - 2;
	}
	size_t prog_entry_count() const
	{
		return max_entries;
	}
	int32_t prog_entry_at(size_t i) const
	{
		return reinterpret_cast<const int32_t *>(data.get())[i];
	}
};

struct ringbuf_map_impl {
	uint32_t max_ent;
	offset_ptr<shm_init_ctx::segment_manager_t> owner;
	offset_ptr<uint64_t> consumer_pos, producer_pos;
	offset_ptr<uint8_t> data;
	mutable robust_shm_recovering_mutex reserve_lock;

	ringbuf_map_impl(uint32_t entries, managed_shared_memory &memory);
	~ringbuf_map_impl()
	{
		owner->deallocate(consumer_pos.get());
	}
};

// HASH, LRU, per-CPU and HASH_OF_MAPS share one Rust table. Only writers
// take a stripe. A killed writer leaves the chain recoverable.
struct hash_map_impl {
	static constexpr size_t stripes = 64;
	offset_ptr<shm_init_ctx::segment_manager_t> owner;
	offset_ptr<uint8_t> data;
	uint32_t key_size, value_size, ncpu, slots;
	size_t stripe_mask;
	bool lru;
	robust_shm_recovering_mutex locks[stripes];

	hash_map_impl(managed_shared_memory &, uint32_t entries,
		      uint32_t key_size, uint32_t value_size, bool lru = false,
		      uint32_t cpus = 0, uint32_t slots = 0);
	~hash_map_impl()
	{
		if (data)
			owner->deallocate(data.get());
	}
	size_t stride() const
	{
		return (size_t(value_size) + 7) & ~size_t(7);
	}
	void *elem_lookup(const void *key, int *err = nullptr,
			  bool from_syscall = false);
	long elem_update(const void *key, const void *value, uint64_t flags,
			 bool from_syscall = true);
	long elem_delete(const void *key, bool from_syscall = true,
			 void *out = nullptr);
	int map_get_next_key(const void *key, void *next_key);
};

// Flat shared-memory state of an LPM trie. It holds only the preallocated
// byte buffer owned by the panic-free no_std Rust core and the recovering
// robust lock that serializes writers; it carries no trie logic. Every
// operation is a direct call to the generated Rust `extern "C"` ABI. A writer
// killed mid-update is recovered by the lock, never poisoned, and leaks at
// most the nodes it was linking.
struct lpm_trie_storage {
	bytes_vec pool;
	mutable robust_shm_recovering_mutex write_lock;
	lpm_trie_storage(const shm_init_ctx &ctx, uint32_t key_size,
			 uint32_t value_size, uint32_t max_entries)
		: pool(bytes_vec_allocator(ctx.segment_manager()))
	{
		const size_t need = bpftime_runtime_rs_lpm_required_bytes(
			key_size, value_size, max_entries);
		pool.resize(need);
		bpftime_runtime_rs_lpm_init(pool.data(), need, key_size,
					    value_size, max_entries);
	}
};

// Shared-memory layout of queue and stack maps. The Rust C ABI receives a
// short-lived descriptor built from these fields for each operation.
struct queue_stack_map_data {
	uint32_t _value_size, _max_entries;
	bytes_vec data;
	uint64_t state = 0;
	mutable robust_shm_recovering_mutex lock;
	queue_stack_map_data(boost::interprocess::managed_shared_memory &memory,
			     uint32_t value_size, uint32_t max_entries);
};

enum class BloomHashAlgorithm { DJB2, JHASH };

struct bloom_filter_map_data {
	uint32_t _value_size, _max_entries, _nr_hashes;
	uint32_t _hash_algorithm, _hash_seed, _bit_array_mask;
	bytes_vec bit_array;
	bloom_filter_map_data(boost::interprocess::managed_shared_memory &memory,
			      uint32_t value_size, uint32_t max_entries,
			      uint32_t nr_hashes,
			      BloomHashAlgorithm algorithm = BloomHashAlgorithm::DJB2);
};

struct stack_trace_map_data {
	uint32_t max_entries = 0, max_stack_entries = 0, pool_size = 0;
	uint64_vec buckets;
	uint64_vec slots;
	uint64_t free_head = 0;
	stack_trace_map_data(boost::interprocess::managed_shared_memory &memory,
			     uint32_t key_size, uint32_t value_size, uint32_t max_entries);
};

// bpf map handler
// all map data will be put on shared memory, so it can be accessed by
// different processes
class bpf_map_handler {
    public:
	bpf_map_attr attr;
	using general_map_impl_ptr = boost::interprocess::offset_ptr<void>;
	using map_refcount_t = std::atomic_uint32_t;
	using map_refcount_ptr = boost::interprocess::offset_ptr<map_refcount_t>;
	bpf_map_type type;
	// Default-zeroed so a rejected over-long copy never leaves garbage.
	char name[BPFTIME_HANDLER_NAME_LEN] = {};
	bpf_map_handler(int id, const char *name,
			boost::interprocess::managed_shared_memory &mem,
			bpf_map_attr attr)
		: bpf_map_handler(id, attr.type, attr.key_size, attr.value_size,
				  attr.max_ents, attr.flags, name, mem)
	{
		this->attr = attr;
	}
	bpf_map_handler(int id, int type, uint32_t key_size,
			uint32_t value_size, uint32_t max_ents, uint64_t flags,
			const char *name,
			boost::interprocess::managed_shared_memory &mem)
		: type((bpf_map_type)type), map_impl_ptr(nullptr),
		  max_entries(max_ents), flags(flags), key_size(key_size),
		  value_size(value_size)
	{
		SPDLOG_DEBUG("Create map with type {}", type);
		this->id = id;
		shm_copy_name(this->name, name);
	}
	bpf_map_handler(const bpf_map_handler &) = delete;
	bpf_map_handler(bpf_map_handler &&other) noexcept
		: attr(other.attr), type(other.type), name{}, id(other.id),
		  map_impl_ptr(other.map_impl_ptr),
		  map_refcnt_ptr(other.map_refcnt_ptr),
		  max_entries(other.max_entries), flags(other.flags),
		  key_size(other.key_size), value_size(other.value_size)
	{
		shm_copy_name(name, other.name);
		other.map_impl_ptr = nullptr;
		other.map_refcnt_ptr = nullptr;
	}
	bpf_map_handler &operator=(const bpf_map_handler &) = delete;
	bpf_map_handler &operator=(bpf_map_handler &&other) noexcept
	{
		if (this == &other)
			return *this;
		attr = other.attr;
		type = other.type;
		shm_copy_name(name, other.name);
		id = other.id;
		map_impl_ptr = other.map_impl_ptr;
		map_refcnt_ptr = other.map_refcnt_ptr;
		max_entries = other.max_entries;
		flags = other.flags;
		key_size = other.key_size;
		value_size = other.value_size;
		other.map_impl_ptr = nullptr;
		other.map_refcnt_ptr = nullptr;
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
	// Lookup returns nullptr on miss or error. Backends can report a
	// negative error through err_out without changing host errno.
	const void *map_lookup_elem(const void *key, bool from_syscall = false,
				    int *err_out = nullptr) const;
	// bpf_map_lookup_percpu_elem: the value of key on cpu in a
	// PERCPU_ARRAY, PERCPU_HASH or LRU_PERCPU_HASH map; nullptr for any
	// other map type, a missing key or cpu >= the number of CPUs.
	const void *map_lookup_percpu_elem(const void *key,
					   uint32_t cpu) const;
	// Mutations return zero on success or a negative error code.
	long map_update_elem(const void *key, const void *value, uint64_t flags,
			     bool from_syscall = false) const;
	long map_delete_elem(const void *key, bool from_syscall = false) const;
	// A missing key starts iteration. -ENOENT marks the end.
	int bpf_map_get_next_key(const void *key, void *next_key,
				 bool from_syscall = false) const;
	void map_free(boost::interprocess::managed_shared_memory &memory) const;
	int map_init(boost::interprocess::managed_shared_memory &memory);
	uint32_t get_userspace_value_size() const;
	std::optional<ringbuf_map_impl *> try_get_ringbuf_map_impl() const;
	std::optional<array_map_impl *> try_get_array_map_impl() const;
	std::shared_ptr<hash_map_impl> retain_hash_map(
		boost::interprocess::managed_shared_memory &memory) const;
	std::shared_ptr<array_map_impl> retain_array_map(
		boost::interprocess::managed_shared_memory &memory) const;
	robust_shm_mutex &get_map_lock() const
	{
		return map_lock;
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
	}
	uint32_t shared_map_refcount() const
	{
		return map_refcnt_ptr.get() != nullptr ?
			       map_refcnt_ptr->load(std::memory_order_acquire) :
			       1;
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

    private:
	int id = 0;
	mutable robust_shm_mutex map_lock;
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

	// Raw SHM implementation for the GPU and kernel-user attach backends.
	void *get_map_impl_raw() const noexcept
	{
		return map_impl_ptr.get();
	}
	// Attach the SHM-allocated GPU implementation built by the attach
	// backend, giving it the same refcount as a built-in map.
	void install_external_map_impl(
		void *raw,
		boost::interprocess::managed_shared_memory &memory) const;
	const array_map_impl *try_get_prog_array_impl() const noexcept
	{
		if (type != bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY)
			return nullptr;
		return static_cast<const array_map_impl *>(
			map_impl_ptr.get());
	}
};

} // namespace bpftime
#endif
