/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */

#include <handler/map_handler.hpp>
#include <bpftime_gpu_hooks.hpp>
#include "linux/bpf.h"
#include <algorithm>
#include <cstdlib>
#include <type_traits>
#include <bpftime_runtime_rs.h>
#include "spdlog/spdlog.h"
#include <cerrno>
#include <platform_utils.hpp>
#include <cstring>
#include <unistd.h>

#if defined(__linux__) && !defined(__x86_64__) && !defined(__aarch64__)
extern "C" long bpftime_raw_bpf_syscall(long, void *, unsigned long);
static constexpr auto native_bpf_syscall = bpftime_raw_bpf_syscall;
#else
static constexpr auto native_bpf_syscall = nullptr;
#endif

namespace bpftime
{

using enum bpf_map_type;

namespace
{
// Per-thread slot for prog-array fd lookup and syscall map-in-map snapshots.
thread_local int32_t tl_fd_slot;

template <typename Fn>
auto with_queue(void *ptr, bpf_map_type type, bool from_syscall, Fn &&fn)
{
	auto *q = static_cast<queue_stack_map_data *>(ptr);
	return with_robust_shm_lock(
		true, from_syscall, q->lock,
		[&]() {
			QueueStackMap h{ uint8_t(type == BPF_MAP_TYPE_STACK),
					 q->_value_size, q->_max_entries,
					 q->data.data(), &q->state };
			return fn(&h);
		},
		"queue_stack_map");
}

template <typename Fn> long with_lpm(void *ptr, bool from_syscall, Fn &&fn)
{
	auto *trie = static_cast<lpm_trie_storage *>(ptr);
	return with_robust_shm_lock(
		true, from_syscall, trie->write_lock,
		[&]() -> long { return fn(trie->pool.data()); }, "lpm_trie");
}

BloomFilter bloom_abi(void *ptr)
{
	auto *b = static_cast<bloom_filter_map_data *>(ptr);
	return { b->_value_size,
		 b->_nr_hashes,
		 b->_hash_seed,
		 b->_bit_array_mask,
		 uint8_t(b->_hash_algorithm ==
			 uint32_t(BloomHashAlgorithm::JHASH)),
		 b->bit_array.data() };
}

StackTraceMap stack_trace_abi(void *ptr)
{
	auto *s = static_cast<stack_trace_map_data *>(ptr);
	return { s->max_entries,    s->max_stack_entries,
		 s->pool_size,	    s->max_stack_entries + 1,
		 s->buckets.data(), s->slots.data(),
		 &s->free_head };
}
} // namespace

// Weak fallbacks for a CPU-only build that never links the NVIDIA backend;
// the backend's strong definitions override these at link time.
extern "C" __attribute__((weak)) int
bpftime_gpu_map_alloc(int, const char *, const bpftime::bpf_map_attr *)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) void bpftime_gpu_map_free(int)
{
}
extern "C" __attribute__((weak)) void *bpftime_gpu_map_lookup(int, const void *,
							      bool)
{
	return nullptr;
}
extern "C" __attribute__((weak)) long
bpftime_gpu_map_update(int, const void *, const void *, uint64_t, bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) long bpftime_gpu_map_delete(int, const void *,
							     bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) int bpftime_gpu_map_next_key(int, const void *,
							      void *, bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) uint64_t bpftime_gpu_map_thread_count(int)
{
	return 0;
}

bpftime_map_ops global_map_ops_table[(int)BPF_MAP_TYPE_MAX] = { { 0 } };

ringbuf_map_impl::ringbuf_map_impl(uint32_t entries, managed_shared_memory &mem)
	: max_ent(entries), owner(mem.get_segment_manager())
{
	// Two position pages followed by the ring and its wrap area.
	const size_t page = getpagesize();
	const size_t bytes = 2 * (page + entries);
	auto *base = static_cast<uint8_t *>(owner->allocate(bytes));
	std::memset(base, 0, bytes);
	consumer_pos = reinterpret_cast<uint64_t *>(base);
	producer_pos = reinterpret_cast<uint64_t *>(base + page);
	data = base + 2 * page;
}

array_map_impl::array_map_impl(managed_shared_memory &mem, array_map_kind k,
			       uint32_t size, uint32_t entries, uint32_t cpus,
			       uint32_t slot_count)
	: owner(mem.get_segment_manager()), kind(k), value_size(size),
	  max_entries(entries), ncpu(cpus), slots(std::max(cpus, slot_count))
{
	size_t bytes;
	const size_t width =
		k == array_map_kind::PER_CPU ?
			size_t(slots) * ((size_t(size) + 7) & ~size_t(7)) :
			size;
	if (__builtin_mul_overflow(width, size_t(entries), &bytes) || !bytes)
		return;
	data = static_cast<uint8_t *>(owner->allocate(bytes));
	const bool fd = k == array_map_kind::PERF_EVENT ||
			k == array_map_kind::PROG_ARRAY;
	std::memset(data.get(), fd ? -1 : 0, bytes);
}

void *array_map_impl::elem_lookup(const void *key, int *err, bool from_syscall)
{
	return bpftime_runtime_rs_array_elem_lookup(
		data.get(), uint32_t(kind), value_size, max_entries, ncpu,
		slots, key, from_syscall ? -1 : INT32_MIN, &tl_fd_slot, err,
		bpftime_is_prog_fd, native_bpf_syscall);
}

long array_map_impl::elem_update(const void *key, const void *value,
				 uint64_t flags, bool from_syscall)
{
	return bpftime_runtime_rs_array_elem_update(
		data.get(), uint32_t(kind), value_size, max_entries, ncpu,
		slots, key, value, flags, from_syscall ? -1 : INT32_MIN,
		bpftime_is_prog_fd, bpftime_bump_async_prog_array_gen,
		native_bpf_syscall);
}

long array_map_impl::elem_delete(const void *key)
{
	return bpftime_runtime_rs_array_elem_delete(
		data.get(), uint32_t(kind), max_entries, key,
		bpftime_bump_async_prog_array_gen);
}

hash_map_impl::hash_map_impl(managed_shared_memory &mem, uint32_t entries,
			     uint32_t key, uint32_t size, bool use_lru,
			     uint32_t cpus, uint32_t slot_count)
	: owner(mem.get_segment_manager()), key_size(key), value_size(size),
	  ncpu(cpus), slots(std::max(cpus, slot_count)),
	  stripe_mask((bpftime_rs_hash_next_pow2(entries) - 1) & (stripes - 1)),
	  lru(use_lru)
{
	const size_t width = slots ? size_t(slots) * stride() : size;
	const size_t bytes =
		bpftime_rs_hash_required_size(entries, key, width, lru);
	if (!bytes)
		return;
	data = static_cast<uint8_t *>(owner->allocate(bytes));
	bpftime_rs_hash_init(data.get(), bytes, entries, key, width, lru);
}

void *hash_map_impl::elem_lookup(const void *key, int *err, bool from_syscall)
{
	if (!slots || from_syscall)
		return bpftime_rs_hash_lookup_ptr(data.get(), key, nullptr,
						  !slots && lru);
	return bpftime_rs_percpu_hash_lookup(data.get(), value_size, key, -1,
					     slots, err);
}

long hash_map_impl::elem_update(const void *key, const void *value,
				uint64_t flags, bool from_syscall)
{
	size_t offset = 0, bytes = value_size;
	if (slots)
		flags = uint32_t(flags);
	if (flags > BPF_EXIST)
		return -EINVAL;
	if (slots) {
		if (from_syscall) {
			bytes = size_t(ncpu) * stride();
		} else {
			const int cpu = my_sched_getcpu();
			if (cpu < 0 || uint32_t(cpu) >= slots)
				return -EINVAL;
			offset = size_t(cpu) * stride();
		}
	}
	auto &lock = locks[bpftime_rs_hash_hash(key, key_size) & stripe_mask];
	for (unsigned attempt = 0;; ++attempt) {
		long rc = with_robust_shm_lock(
			true, from_syscall, lock,
			[&]() -> long {
				return bpftime_rs_hash_upsert(data.get(), key,
							      value, flags,
							      offset, bytes);
			},
			"bpftime_hash_map");
		if (rc != -E2BIG || !lru) [[likely]]
			return rc;
		if (!from_syscall && attempt == 3)
			return -ENOMEM;
		// Release the insertion stripe before taking the victim stripe.
		uint32_t victim[4]{};
		rc = bpftime_rs_hash_evict_prepare(data.get(), victim);
		if (!rc)
			rc = with_robust_shm_lock(
				true, from_syscall, locks[victim[0]],
				[&]() -> long {
					return bpftime_rs_hash_evict_commit(
						data.get(), victim[1],
						victim[2], victim[3]);
				},
				"bpftime_hash_map_lru");
		if (rc < 0 && rc != -EAGAIN)
			return rc;
	}
}

long hash_map_impl::elem_delete(const void *key, bool from_syscall, void *out)
{
	auto &lock = locks[bpftime_rs_hash_hash(key, key_size) & stripe_mask];
	return with_robust_shm_lock(
		true, from_syscall, lock,
		[&]() -> long {
			// Never copy private vCPU slots to userspace.
			return bpftime_rs_hash_erase(
				data.get(), key, out,
				out ? size_t(ncpu) * stride() : 0);
		},
		"bpftime_hash_map");
}

int hash_map_impl::map_get_next_key(const void *key, void *next_key)
{
	return bpftime_rs_hash_get_next_key(data.get(), key, next_key);
}

uint32_t bpf_map_handler::get_userspace_value_size() const
{
	auto *p = map_impl_ptr.get();
	uint32_t ncpu = !p ? 0 :
			backend == BPF_MAP_TYPE_ARRAY ?
			     static_cast<array_map_impl *>(p)->ncpu :
			backend == BPF_MAP_TYPE_HASH ?
			     static_cast<hash_map_impl *>(p)->ncpu :
			     0;
	uint64_t threads = backend == BPF_MAP_TYPE_GPU_HASH_MAP ?
				   bpftime_gpu_map_thread_count(id) :
				   0;
	return bpftime_rs_map_value_size(int(type), attr.value_size, ncpu,
					 threads ? threads :
						   attr.gpu_thread_count);
}

const void *bpf_map_handler::map_lookup_elem(const void *key, bool from_syscall,
					     int *err_out) const
{
	if (from_syscall && (attr.flags & BPF_F_WRONLY)) {
		if (err_out)
			*err_out = -EPERM;
		return nullptr;
	}
	auto *ptr = map_impl_ptr.get();
	if (backend == BPF_MAP_TYPE_ARRAY) [[likely]]
		return static_cast<array_map_impl *>(ptr)->elem_lookup(
			key, err_out, from_syscall);
	switch (backend) {
	case BPF_MAP_TYPE_HASH: {
		auto *map = static_cast<hash_map_impl *>(ptr);
		if (type != BPF_MAP_TYPE_HASH_OF_MAPS) [[likely]]
			return map->elem_lookup(key, err_out, from_syscall);
		// Copy under the slot generation check. A zero id is empty.
		int inner;
		if (!bpftime_rs_hash_lookup_ptr(map->data.get(), key, &inner,
						0) ||
		    !inner)
			return nullptr;
		if (!from_syscall)
			return reinterpret_cast<void *>(uintptr_t(inner));
		tl_fd_slot = inner;
		return &tl_fd_slot;
	}
	// LPM lookups stay lock-free; account a Rust-side retry exhaustion as
	// a trylock skip, exactly like the previous implementation.
	case BPF_MAP_TYPE_LPM_TRIE: {
		int err = 0;
		void *value = bpftime_runtime_rs_lpm_lookup(
			static_cast<lpm_trie_storage *>(ptr)->pool.data(), key,
			&err);
		if (value == nullptr && err == -EBUSY)
			shm_trylock_skips.fetch_add(1,
						    std::memory_order_relaxed);
		if (err_out)
			*err_out = err;
		return value;
	}
	case BPF_MAP_TYPE_QUEUE:
		return with_queue(ptr, type, from_syscall,
				  bpftime_rs_queue_stack_lookup);
	case BPF_MAP_TYPE_STACK_TRACE: {
		if (!key)
			return nullptr;
		auto h = stack_trace_abi(ptr);
		return bpftime_rs_stacktrace_lookup(
			&h, *static_cast<const uint32_t *>(key));
	}
	case BPF_MAP_TYPE_BLOOM_FILTER:
		break;
	case BPF_MAP_TYPE_KERNEL_USER_ARRAY:
		return bpftime_kernel_user_map_lookup((int)type, ptr, key);
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return bpftime_gpu_map_lookup(id, key, from_syscall);
	default:
		if (auto lookup = global_map_ops_table[(int)type].elem_lookup)
			return lookup(id, key, from_syscall);
	}
	if (err_out)
		*err_out = -EOPNOTSUPP;
	return nullptr;
}

const void *bpf_map_handler::map_lookup_percpu_elem(const void *key,
						    uint32_t cpu) const
{
	auto *ptr = map_impl_ptr.get();
	if (!ptr)
		return nullptr;
	if (backend == BPF_MAP_TYPE_ARRAY) {
		auto *a = static_cast<array_map_impl *>(ptr);
		return bpftime_runtime_rs_percpu_lookup_bounded(
			a->data.get(), (size_t(a->value_size) + 7) & ~size_t(7),
			a->max_entries, a->slots, a->ncpu, key, cpu);
	}
	if (backend == BPF_MAP_TYPE_HASH) {
		auto *h = static_cast<hash_map_impl *>(ptr);
		return bpftime_rs_percpu_hash_lookup(h->data.get(),
						     h->value_size, key, cpu,
						     h->ncpu, nullptr);
	}
	return nullptr;
}

long bpf_map_handler::map_update_elem(const void *key, const void *value,
				      uint64_t flags, bool from_syscall) const
{
	if (from_syscall || type == BPF_MAP_TYPE_HASH_OF_MAPS) {
		if (int rc = bpftime_rs_map_check_op(1, int(type), int(backend),
						     attr.flags, from_syscall,
						     true))
			return rc;
	}
	auto *ptr = map_impl_ptr.get();
	if (backend == BPF_MAP_TYPE_ARRAY) [[likely]]
		return static_cast<array_map_impl *>(ptr)->elem_update(
			key, value, flags, from_syscall);
	switch (backend) {
	case BPF_MAP_TYPE_HASH:
		return static_cast<hash_map_impl *>(ptr)->elem_update(
			key, value, flags, from_syscall);
	case BPF_MAP_TYPE_LPM_TRIE:
		return with_lpm(ptr, from_syscall, [&](uint8_t *pool) {
			return bpftime_runtime_rs_lpm_update(pool, key, value,
							     flags);
		});
	case BPF_MAP_TYPE_STACK_TRACE:
		return -ENOTSUP;
	case BPF_MAP_TYPE_QUEUE:
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return map_push_elem(value, flags, from_syscall);
	case BPF_MAP_TYPE_KERNEL_USER_ARRAY:
		return bpftime_kernel_user_map_update((int)type, ptr, key,
						      value, flags);
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return bpftime_gpu_map_update(id, key, value, flags,
					      from_syscall);
	default:
		if (auto fn = global_map_ops_table[(int)type].elem_update)
			return fn(id, key, value, flags, from_syscall);
		return -EOPNOTSUPP;
	}
}

int bpf_map_handler::bpf_map_get_next_key(const void *key, void *next_key,
					  bool from_syscall) const
{
	if (int rc = bpftime_rs_map_check_op(4, int(type), int(backend),
					     attr.flags, from_syscall,
					     next_key != nullptr))
		return rc;
	auto *ptr = map_impl_ptr.get();
	switch (backend) {
	case BPF_MAP_TYPE_ARRAY:
#if !__linux__ && defined(BPFTIME_BUILD_WITH_LIBBPF)
		// Non-Linux prog arrays historically use the extension table.
		if (type == BPF_MAP_TYPE_PROG_ARRAY)
			break;
#endif
		// Dense iteration depends only on the number of entries.
		return bpftime_runtime_rs_array_next_key(attr.max_ents, key,
							 next_key);
	case BPF_MAP_TYPE_HASH:
		return static_cast<hash_map_impl *>(ptr)->map_get_next_key(
			key, next_key);
	case BPF_MAP_TYPE_LPM_TRIE:
		return bpftime_runtime_rs_lpm_next_key(
			static_cast<lpm_trie_storage *>(ptr)->pool.data(), key,
			next_key);
	case BPF_MAP_TYPE_STACK_TRACE: {
		if (!next_key)
			return -EINVAL;
		auto h = stack_trace_abi(ptr);
		return bpftime_rs_stacktrace_next_key(
			&h, static_cast<const uint32_t *>(key),
			static_cast<uint32_t *>(next_key));
	}
	case BPF_MAP_TYPE_QUEUE:
		return -EINVAL;
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return -EOPNOTSUPP;
	case BPF_MAP_TYPE_KERNEL_USER_ARRAY:
		return bpftime_kernel_user_map_next_key((int)type, ptr, key,
							next_key);
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return bpftime_gpu_map_next_key(id, key, next_key,
						from_syscall);
	default:
		break;
	}
	if (auto fn = global_map_ops_table[(int)type].map_get_next_key)
		return fn(id, key, next_key, from_syscall);
	return -EOPNOTSUPP;
}

long bpf_map_handler::remove_elem(const void *key, void *out, bool take,
				  bool from_syscall) const
{
	if (take || from_syscall || type == BPF_MAP_TYPE_ARRAY_OF_MAPS ||
	    type == BPF_MAP_TYPE_HASH_OF_MAPS) {
		if (int rc = bpftime_rs_map_check_op(
			    take ? 3 : 2, int(type), int(backend), attr.flags,
			    from_syscall, out != nullptr))
			return rc;
	}
	if (take && backend == BPF_MAP_TYPE_QUEUE)
		return read_elem(out, true, from_syscall);
	auto *ptr = map_impl_ptr.get();
	switch (backend) {
	case BPF_MAP_TYPE_HASH:
		return static_cast<hash_map_impl *>(ptr)->elem_delete(
			key, from_syscall, out);
	case BPF_MAP_TYPE_ARRAY:
		return static_cast<array_map_impl *>(ptr)->elem_delete(key);
	case BPF_MAP_TYPE_STACK_TRACE: {
		if (!key)
			return -EINVAL;
		auto h = stack_trace_abi(ptr);
		return bpftime_rs_stacktrace_remove(
			&h, *static_cast<const uint32_t *>(key),
			static_cast<uint64_t *>(out));
	}
	case BPF_MAP_TYPE_QUEUE:
		return -EINVAL;
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return -EOPNOTSUPP;
	case BPF_MAP_TYPE_LPM_TRIE:
		return with_lpm(ptr, from_syscall, [&](uint8_t *pool) {
			return bpftime_runtime_rs_lpm_delete(pool, key);
		});
	case BPF_MAP_TYPE_KERNEL_USER_ARRAY:
		return bpftime_kernel_user_map_delete((int)type, ptr, key);
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return bpftime_gpu_map_delete(id, key, from_syscall);
	default:
		if (auto fn = global_map_ops_table[(int)type].elem_delete)
			return fn(id, key, from_syscall);
		return -EOPNOTSUPP;
	}
}

queue_stack_map_data::queue_stack_map_data(managed_shared_memory &memory,
					   uint32_t value_size,
					   uint32_t max_entries)
	: _value_size(value_size), _max_entries(max_entries),
	  data(size_t(value_size) * max_entries, memory.get_segment_manager())
{
}

bloom_filter_map_data::bloom_filter_map_data(managed_shared_memory &memory,
					     uint32_t value_size,
					     uint32_t max_entries,
					     uint32_t nr_hashes,
					     BloomHashAlgorithm algorithm)
	: _value_size(value_size), _max_entries(max_entries),
	  _nr_hashes(nr_hashes),
	  _hash_algorithm(static_cast<uint32_t>(algorithm)),
	  bit_array(memory.get_segment_manager())
{
	uint64_t seed = 0;
	_hash_seed = static_cast<uint32_t>(bpftime_rs_prandom_u32(&seed));
	uint64_t bits = bpftime_rs_bloom_bits_needed(max_entries, nr_hashes);
	_bit_array_mask = static_cast<uint32_t>(bits - 1);
	bit_array.resize(static_cast<size_t>((bits + 7) / 8));
}

stack_trace_map_data::stack_trace_map_data(managed_shared_memory &memory,
					   uint32_t key_size,
					   uint32_t value_size,
					   uint32_t max_entries_)
	: buckets(memory.get_segment_manager()),
	  slots(memory.get_segment_manager())
{
	if (key_size != sizeof(uint32_t) || value_size % sizeof(uint64_t) != 0)
		return;
	max_stack_entries = value_size / sizeof(uint64_t);
	uint32_t stride = 0;
	uint64_t slots_bytes = 0;
	if (!bpftime_rs_stacktrace_layout(max_entries_, max_stack_entries,
					  &pool_size, &stride, &slots_bytes))
		return;
	max_entries = max_entries_;
	buckets.resize(max_entries);
	slots.resize(size_t(pool_size) * stride);
	auto h = stack_trace_abi(this);
	bpftime_rs_stacktrace_init(&h);
}

template <typename T, typename... Args>
int bpf_map_handler::init_impl(managed_shared_memory &memory, Args &&...args)
{
	auto *impl = shm_construct<T>(memory, anonymous_instance,
				      std::forward<Args>(args)...);
	if constexpr (std::is_same_v<T, hash_map_impl> ||
		      std::is_same_v<T, array_map_impl>) {
		// Empty arrays have always exposed a null backing pointer.
		if (!impl->data && (std::is_same_v<T, hash_map_impl> ||
				    (attr.max_ents && attr.value_size))) {
			memory.destroy_ptr(impl);
			return -E2BIG;
		}
	}
	install_external_map_impl(impl, memory);
	return 0;
}

int bpf_map_handler::map_init(managed_shared_memory &memory)
{
	if (map_impl_ptr)
		return 0;
	const auto key_size = attr.key_size, value_size = attr.value_size;
	const auto max_entries = attr.max_ents;
	const auto page =
		type == BPF_MAP_TYPE_LRU_PERCPU_HASH ? getpagesize() : 0;
	const auto plan = bpftime_rs_map_plan((int)type, key_size, value_size,
					      max_entries, attr.flags,
					      attr.map_extra, page);
	if (plan.backend < 0)
		return plan.backend;
	backend = bpf_map_type(plan.backend);

	switch (backend) {
	case BPF_MAP_TYPE_HASH:
		return init_impl<hash_map_impl>(memory, memory, max_entries,
						key_size, value_size, plan.lru,
						plan.ncpu, plan.slots);
	case BPF_MAP_TYPE_ARRAY:
		return init_impl<array_map_impl>(
			memory, memory, array_map_kind(plan.array_kind),
			value_size, max_entries, plan.ncpu, plan.slots);
	case BPF_MAP_TYPE_RINGBUF:
		return init_impl<ringbuf_map_impl>(memory, max_entries, memory);
	case BPF_MAP_TYPE_QUEUE:
		return init_impl<queue_stack_map_data>(memory, memory,
						       value_size, max_entries);
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return init_impl<bloom_filter_map_data>(
			memory, memory, value_size, max_entries, plan.hashes,
			BloomHashAlgorithm::JHASH);
	case BPF_MAP_TYPE_STACK_TRACE:
		return init_impl<stack_trace_map_data>(memory, memory, key_size,
						       value_size, max_entries);
	case BPF_MAP_TYPE_LPM_TRIE:
		return init_impl<lpm_trie_storage>(memory, shm_init_ctx(memory),
						   key_size, value_size,
						   max_entries);
	case BPF_MAP_TYPE_KERNEL_USER_ARRAY: {
		int rc = 0;
		void *raw = bpftime_kernel_user_map_alloc(id, name, attr,
							  memory, &rc);
		if (raw)
			install_external_map_impl(raw, memory);
		return raw ? 0 : rc;
	}
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		return bpftime_gpu_map_alloc(id, name, &attr);
	default:
		if (!bpftime_get_runtime_config().allow_non_buildin_map_types)
			return -EOPNOTSUPP;
		if (auto fn = global_map_ops_table[(int)type].alloc_map)
			return fn(id, name, attr);
		return 0;
	}
}

std::shared_ptr<array_map_impl>
bpf_map_handler::retain_array_map(managed_shared_memory &memory) const
{
	auto array = try_get_array_map_impl();
	return retain_impl(memory, array.value_or(nullptr));
}

std::shared_ptr<hash_map_impl>
bpf_map_handler::retain_hash_map(managed_shared_memory &memory) const
{
	if (type != BPF_MAP_TYPE_HASH)
		return {};
	return retain_impl(memory,
			   static_cast<hash_map_impl *>(map_impl_ptr.get()));
}

template <typename T>
std::shared_ptr<T> bpf_map_handler::retain_impl(managed_shared_memory &memory,
						T *ptr) const
{
	if (!ptr || !map_refcnt_ptr)
		return {};
	auto *refs = map_refcnt_ptr.get();
	refs->fetch_add(1, std::memory_order_relaxed);
	return { ptr, [refs, &memory](T *ptr) {
			// Teardown may already have unmapped the process's SHM
			// view.
			if (!bpftime_global_shm_is_initialized())
				return;
			if (refs->fetch_sub(1, std::memory_order_acq_rel) ==
			    1) {
				memory.destroy_ptr(ptr);
				memory.destroy_ptr(refs);
			}
		} };
}

void bpf_map_handler::map_free(managed_shared_memory &memory) const
{
	auto *impl = map_impl_ptr.get();
	if (!impl)
		return;
	auto *refs = map_refcnt_ptr.get();
	map_refcnt_ptr = nullptr;
	if (refs) {
		if (refs->fetch_sub(1, std::memory_order_acq_rel) > 1) {
			map_impl_ptr = nullptr;
			return;
		}
		memory.destroy_ptr(refs);
	}

	switch (backend) {
	case BPF_MAP_TYPE_HASH:
		memory.destroy_ptr(static_cast<hash_map_impl *>(impl));
		break;
	case BPF_MAP_TYPE_ARRAY:
		memory.destroy_ptr(static_cast<array_map_impl *>(impl));
		break;
	case BPF_MAP_TYPE_QUEUE:
		memory.destroy_ptr(static_cast<queue_stack_map_data *>(impl));
		break;
	case BPF_MAP_TYPE_STACK_TRACE:
		memory.destroy_ptr(static_cast<stack_trace_map_data *>(impl));
		break;
	case BPF_MAP_TYPE_BLOOM_FILTER:
		memory.destroy_ptr(static_cast<bloom_filter_map_data *>(impl));
		break;
	case BPF_MAP_TYPE_LPM_TRIE:
		memory.destroy_ptr(static_cast<lpm_trie_storage *>(impl));
		break;
	case BPF_MAP_TYPE_RINGBUF:
		memory.destroy_ptr(static_cast<ringbuf_map_impl *>(impl));
		break;
	case BPF_MAP_TYPE_KERNEL_USER_ARRAY:
		bpftime_kernel_user_map_free((int)type, impl, memory);
		break;
	case BPF_MAP_TYPE_GPU_HASH_MAP:
		bpftime_gpu_map_free(id);
		break;
	default:
		if (auto fn = global_map_ops_table[(int)type].map_free)
			fn(id);
	}
	map_impl_ptr = nullptr;
}

int bpftime_register_map_ops(int map_type, bpftime_map_ops *ops)
{
	if (!ops || map_type < 0 || map_type >= (int)BPF_MAP_TYPE_MAX) {
		SPDLOG_ERROR("Invalid map registration for type {}", map_type);
		return -1;
	}
	global_map_ops_table[map_type] = *ops;
	return 0;
}

void bpf_map_handler::install_external_map_impl(
	void *raw, managed_shared_memory &memory) const
{
	map_impl_ptr = raw;
	if (map_refcnt_ptr.get() == nullptr) {
		map_refcnt_ptr = shm_construct<map_refcount_t>(
			memory, anonymous_instance, 1);
	} else {
		map_refcnt_ptr->store(1, std::memory_order_relaxed);
	}
}

long bpf_map_handler::map_push_elem(const void *value, uint64_t flags,
				    bool from_syscall) const
{
	if (int rc = bpftime_rs_map_check_op(5, int(type), int(backend),
					     attr.flags, from_syscall,
					     value != nullptr))
		return rc;
	if (backend == BPF_MAP_TYPE_BLOOM_FILTER) {
		auto h = bloom_abi(map_impl_ptr.get());
		return bpftime_rs_bloom_push(&h, value, flags);
	}
	return with_queue(
		map_impl_ptr.get(), type, from_syscall, [&](QueueStackMap *h) {
			return bpftime_rs_queue_stack_push(h, value, flags);
		});
}

long bpf_map_handler::read_elem(void *value, bool pop, bool from_syscall) const
{
	if (int rc = bpftime_rs_map_check_op(pop ? 7 : 6, int(type),
					     int(backend), attr.flags,
					     from_syscall, value != nullptr))
		return rc;
	if (backend == BPF_MAP_TYPE_BLOOM_FILTER) {
		auto h = bloom_abi(map_impl_ptr.get());
		return bpftime_rs_bloom_peek(&h, value);
	}
	return with_queue(
		map_impl_ptr.get(), type, from_syscall, [&](QueueStackMap *h) {
			return bpftime_rs_queue_stack_read(h, value, pop);
		});
}
} // namespace bpftime

// Keep the original C++ registration symbol for existing clients.
extern "C" int bpftime_register_map_ops(int type, bpftime::bpftime_map_ops *ops)
{
	return bpftime::bpftime_register_map_ops(type, ops);
}
