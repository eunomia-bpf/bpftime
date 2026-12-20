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
#include <unistd.h>
#include <atomic>
#include <optional>

namespace bpftime
{

// Fixed SHM allocations. Only relative pointers survive across mappings.
enum class array_map_kind : uint8_t {
	PLAIN,
	PER_CPU,
	PERF_EVENT,
	PROG_ARRAY,
	MAP_OF_MAPS,
};

template <bool Hash> struct fixed_map {
	// Standalone callers only need the fixed layout. Keep a full
	// dispatch plan in the handler alone.
	uint32_t key, size, entries, ncpu, slots;
	uint8_t kind;
	bool lru;
	MapPlan layout() const
	{
		return bpftime_rs_fixed_plan(
			key, size, entries, Hash ? -1 : kind, lru, ncpu, slots);
	}
	shm_offset_ptr<shm_init_ctx::segment_manager_t> owner;
	shm_offset_ptr<uint8_t> data;

	fixed_map(managed_shared_memory &mem, MapPlan p)
		: key(p.key), size(p.size), entries(p.entries), ncpu(p.ncpu),
		  slots(p.slots), kind(p.array_kind), lru(p.lru),
		  owner(mem.get_segment_manager())
	{
		if (p.bytes) {
			// Keep adjacent hash slots from straddling an extra
			// cache line.
			data = static_cast<uint8_t *>(owner->allocate(
				p.bytes, Hash ? 64 : alignof(max_align_t)));
			bpftime_rs_map_init_data(&p, data.get());
		}
	}
	~fixed_map()
	{
		if (data)
			owner->deallocate(data.get());
	}
	fixed_map(const fixed_map &) = delete;
	fixed_map &operator=(const fixed_map &) = delete;
	void *elem_lookup(const void *k, int *err = nullptr, bool sys = false)
	{
		auto plan = layout();
		return bpftime_rs_map_lookup(&plan, data.get(), this, k, sys,
					     err);
	}
	long elem_update(const void *k, const void *v, uint64_t f,
			 bool sys = Hash)
	{
		auto plan = layout();
		return bpftime_rs_map_update(&plan, data.get(), this, k, v, f,
					     sys);
	}
	long elem_delete(const void *k, bool sys = Hash, void *out = nullptr)
	{
		auto plan = layout();
		return bpftime_rs_map_op(&plan, data.get(), this, 2, k, out, 0,
					 sys);
	}
	int map_get_next_key(const void *k, void *next)
	{
		auto plan = layout();
		return bpftime_rs_map_op(&plan, data.get(), this, 4, k, next, 0,
					 false);
	}
};
struct array_map_impl : fixed_map<false> {
	using fixed_map::fixed_map;
	array_map_impl(managed_shared_memory &m, array_map_kind k,
		       uint32_t size, uint32_t n, uint32_t cpus = 0,
		       uint32_t slots = 0)
		: fixed_map(m, bpftime_rs_fixed_plan(4, size, n, int(k), false,
						     cpus, slots))
	{
	}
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
		return -2 - v;
	}
	size_t prog_entry_count() const
	{
		return entries;
	}
	int32_t prog_entry_at(size_t i) const
	{
		return reinterpret_cast<const int32_t *>(data.get())[i];
	}
};

struct ringbuf_map_impl {
	uint32_t max_ent;
	shm_array<uint64_t> storage;
	shm_offset_ptr<uint64_t> consumer_pos, producer_pos;
	shm_offset_ptr<uint8_t> data;
	mutable robust_shm_recovering_mutex reserve_lock;
	ringbuf_map_impl(uint32_t n, managed_shared_memory &mem)
		: max_ent(n), storage(bpftime_rs_ring_words(n, getpagesize()),
				      mem.get_segment_manager()),
		  consumer_pos(storage.data()),
		  producer_pos(storage.data() + getpagesize() / 8),
		  data(reinterpret_cast<uint8_t *>(storage.data()) +
		       2 * getpagesize())
	{
	}
};

// HASH, LRU, per-CPU and HASH_OF_MAPS share one Rust table. Only writers
// take a stripe. A killed writer leaves the chain recoverable.
struct hash_map_impl : fixed_map<true> {
	static constexpr size_t stripes = 64;
	robust_shm_recovering_mutex locks[stripes];
	using fixed_map::fixed_map;
	hash_map_impl(managed_shared_memory &m, uint32_t n, uint32_t key,
		      uint32_t size, bool lru = false, uint32_t cpus = 0,
		      uint32_t slots = 0)
		: fixed_map(m, bpftime_rs_fixed_plan(key, size, n, -1, lru,
						     cpus, slots))
	{
	}
};

static_assert(hash_map_impl::stripes == 64); // Rust expects [ShmLock; 64].

// A killed writer leaks at most the nodes it was linking. Readers never lock.
struct lpm_trie_storage {
	bytes_vec pool;
	mutable robust_shm_recovering_mutex write_lock;
	lpm_trie_storage(const shm_init_ctx &ctx, uint32_t key_size,
			 uint32_t value_size, uint32_t max_entries)
		: pool(bpftime_runtime_rs_lpm_required_bytes(
			       key_size, value_size, max_entries),
		       ctx.segment_manager())
	{
		bpftime_runtime_rs_lpm_init(pool.data(), pool.size(), key_size,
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
	queue_stack_map_data(managed_shared_memory &m, const MapPlan &p)
		: _value_size(p.size), _max_entries(p.entries),
		  data(p.bytes, m.get_segment_manager())
	{
	}
};

enum class BloomHashAlgorithm { DJB2, JHASH };

struct bloom_filter_map_data {
	uint32_t _value_size, _nr_hashes, _hash_seed, _bit_array_mask;
	bytes_vec bit_array;
	bloom_filter_map_data(managed_shared_memory &m, uint32_t size,
			      uint32_t n, uint32_t hashes,
			      [[maybe_unused]] BloomHashAlgorithm algo =
				      BloomHashAlgorithm::DJB2)
		: _value_size(size), _nr_hashes(hashes),
		  bit_array(bpftime_rs_bloom_init(n, hashes, &_hash_seed,
						  &_bit_array_mask),
			    m.get_segment_manager())
	{
	}
};

struct stack_trace_map_data {
	uint32_t max_entries, max_stack_entries, pool_size, stride;
	shm_array<uint64_t> buckets, slots;
	uint64_t free_head = 0;
	stack_trace_map_data(managed_shared_memory &m, uint32_t key,
			     uint32_t size, uint32_t n)
		: stack_trace_map_data(m, bpftime_rs_trace_plan(key, size, n))
	{
	}
	stack_trace_map_data(managed_shared_memory &m, StackTraceMap h)
		: max_entries(h.max_entries),
		  max_stack_entries(h.max_stack_entries),
		  pool_size(h.pool_size), stride(h.stride),
		  buckets(max_entries, m.get_segment_manager()),
		  slots(size_t(pool_size) * stride, m.get_segment_manager())
	{
		auto map = view();
		bpftime_rs_stacktrace_init(&map);
	}
	StackTraceMap view()
	{
		return { max_entries,	 max_stack_entries, pool_size, stride,
			 buckets.data(), slots.data(),	    &free_head };
	}
};

// Keep the GPU lock with the implementation, so empty handler slots
// need neither a mutex nor a separate allocation for the plan.
struct map_refs {
	uint32_t count = 1;
	robust_shm_mutex lock;
};

struct map_binding;
extern "C" void bpftime_host_detach(map_binding &, map_refs *);
class bpf_map_handler {
    public:
	bpf_map_attr attr;

	bpf_map_type type;
	// Default-zeroed so a rejected over-long copy never leaves garbage.
	char name[BPFTIME_HANDLER_NAME_LEN] = {};
	bpf_map_handler(int id, const char *name, managed_shared_memory &mem,
			bpf_map_attr attr)
		: attr(attr), type(bpf_map_type(attr.type)), id(id)
	{
		shm_copy_name(this->name, name);
	}
	bpf_map_handler(int id, int type, uint32_t key_size,
			uint32_t value_size, uint32_t max_ents, uint64_t flags,
			const char *name, managed_shared_memory &mem)
		: bpf_map_handler(id, name, mem,
				  { type, key_size, value_size, max_ents,
				    flags })
	{
	}
	bpf_map_handler(bpf_map_handler &&other) noexcept
	{
		*this = std::move(other);
	}
	bpf_map_handler &operator=(bpf_map_handler &&other) noexcept
	{
		if (this == &other)
			return *this;
		attr = other.attr;
		type = other.type;
		shm_copy_name(name, other.name);
		id = other.id;
		share_map_impl_from(other);
		other.data = nullptr;
		other.map_impl_ptr = nullptr;
		other.map_refcnt_ptr = nullptr;
		return *this;
	}
	const void *map_lookup_elem(const void *k, bool sys = false,
				    int *err = nullptr) const
	{
		return bpftime_rs_map_lookup(&plan, data.get(),
					     map_impl_ptr.get(), k, sys, err);
	}
	const void *map_lookup_percpu_elem(const void *k, uint32_t cpu) const
	{
		return bpftime_rs_map_cpu(&plan, data.get(), k, cpu);
	}
	long map_update_elem(const void *k, const void *v, uint64_t f,
			     bool sys = false) const
	{
		return bpftime_rs_map_update(&plan, data.get(),
					     map_impl_ptr.get(), k, v, f, sys);
	}
	long map_delete_elem(const void *k, bool sys = false) const
	{
		return op(2, k, nullptr, sys);
	}
	int bpf_map_get_next_key(const void *k, void *v, bool sys = false) const
	{
		return op(4, k, v, sys);
	}
	void map_free(managed_shared_memory &memory) const;
	int map_init(managed_shared_memory &memory);
	uint32_t get_userspace_value_size() const
	{
		return bpftime_rs_map_value_size(&plan, attr.gpu_thread_count);
	}
	std::optional<array_map_impl *> try_get_array_map_impl() const
	{
		if (type != bpf_map_type::BPF_MAP_TYPE_ARRAY)
			return {};
		return static_cast<array_map_impl *>(map_impl_ptr.get());
	}
	robust_shm_mutex &get_map_lock() const
	{
		return map_refcnt_ptr->lock;
	}
	bool has_map_impl() const
	{
		return bool(map_impl_ptr);
	}
	bool can_share_map_impl() const
	{
		return map_impl_ptr && map_refcnt_ptr;
	}
	void share_map_impl_from(const bpf_map_handler &other)
	{
		plan = other.plan;
		plan.id = id;
		data = other.data;
		map_impl_ptr = other.map_impl_ptr;
		map_refcnt_ptr = other.map_refcnt_ptr;
	}
	uint32_t shared_map_refcount() const
	{
		return bpftime_rs_map_refs(map_refcnt_ptr.get(), false);
	}
	void inc_map_refcount() const
	{
		bpftime_rs_map_refs(map_refcnt_ptr.get(), true);
	}
	long map_push_elem(const void *v, uint64_t f, bool sys = false) const
	{
		return op(5, v, nullptr, sys, f);
	}
	long map_pop_elem(void *v, bool sys = false) const
	{
		return op(7, nullptr, v, sys);
	}
	long map_lookup_and_delete_elem(const void *k, void *v,
					bool sys = false) const
	{
		return op(3, k, v, sys);
	}
	long map_peek_elem(void *v, bool sys = false) const
	{
		return op(6, nullptr, v, sys);
	}
	uint32_t get_key_size() const
	{
		return attr.key_size;
	}
	uint32_t get_value_size() const
	{
		return attr.value_size;
	}
	uint32_t get_max_entries() const
	{
		return attr.max_ents;
	}
	// Raw SHM implementation for the GPU and kernel-user attach backends.
	void *get_map_impl_raw() const noexcept
	{
		return map_impl_ptr.get();
	}
	void install_external_map_impl(void *raw,
				       managed_shared_memory &memory) const;
	const array_map_impl *try_get_prog_array_impl() const noexcept
	{
		if (type != bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY)
			return nullptr;
		return static_cast<const array_map_impl *>(map_impl_ptr.get());
	}

    private:
	friend struct map_binding;
	friend void bpftime_host_detach(map_binding &, map_refs *);
	template <class T> friend class retained_map;
	int id = 0;
	mutable shm_offset_ptr<void> map_impl_ptr;
	mutable shm_offset_ptr<map_refs> map_refcnt_ptr;
	mutable MapPlan plan{};
	mutable shm_offset_ptr<uint8_t> data;
	long op(uint32_t code, const void *k, void *v, bool sys,
		uint64_t flags = 0) const
	{
		return bpftime_rs_map_op(&plan, data.get(), map_impl_ptr.get(),
					 code, k, v, flags, sys);
	}
};

} // namespace bpftime
#endif
