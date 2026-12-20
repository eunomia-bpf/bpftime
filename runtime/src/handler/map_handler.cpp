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
#include <ctime>
#if defined(__linux__)
#include <sys/random.h>
#endif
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

namespace {
// Kernel bpf() ABI: BPF_F_RDONLY / BPF_F_WRONLY set the map fd's file mode
// (FMODE_CAN_READ / FMODE_CAN_WRITE) and restrict fd-based syscall access only.
// BPF-program helper calls pass from_syscall == false and are governed
// separately by BPF_F_RDONLY_PROG / BPF_F_WRONLY_PROG (currently unrestricted).
static inline bool syscall_denied_by_flags(const uint64_t &map_flags,
					   bool from_syscall,
					   uint64_t forbidden_flags) noexcept
{
	if (!from_syscall) [[likely]]
		return false;
	return (map_flags & forbidden_flags) != 0;
}

// Per-thread slot for the syscall map-in-map inner fd snapshot.
thread_local int tl_map_in_map_fd_snapshot;

// Runtime type predicates replacing the old per-type C++ class traits.
static inline bool is_percpu_map_type(bpf_map_type type) noexcept
{
	return type == BPF_MAP_TYPE_PERCPU_ARRAY ||
	       type == BPF_MAP_TYPE_PERCPU_HASH ||
	       type == BPF_MAP_TYPE_LRU_PERCPU_HASH;
}

static inline bool is_map_in_map_type(bpf_map_type type) noexcept
{
	return type == BPF_MAP_TYPE_ARRAY_OF_MAPS ||
	       type == BPF_MAP_TYPE_HASH_OF_MAPS;
}

uint32_t generate_bloom_seed() noexcept
{
	uint32_t seed = 0;
#if defined(__linux__)
	if (getrandom(&seed, sizeof(seed), GRND_NONBLOCK) ==
	    static_cast<ssize_t>(sizeof(seed)))
		return seed;
#elif defined(__APPLE__)
	return arc4random();
#endif
	struct timespec ts {};
	if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
		uint64_t ns = static_cast<uint64_t>(ts.tv_sec) *
				      1000000000ULL +
			      static_cast<uint64_t>(ts.tv_nsec);
		return static_cast<uint32_t>(ns) ^
		       static_cast<uint32_t>(ns >> 32) ^ 0x9e3779b9u;
	}
	return 0x9e3779b9u;
}

QueueStackMap queue_stack_abi(queue_stack_map_data *impl, bpf_map_type type)
{
	return { static_cast<uint8_t>(type == BPF_MAP_TYPE_STACK),
		 impl->_value_size, impl->_max_entries, impl->data.data(),
		 &impl->state };
}

BloomFilter bloom_abi(bloom_filter_map_data *impl)
{
	return { impl->_value_size, impl->_nr_hashes, impl->_hash_seed,
		 impl->_bit_array_mask,
		 static_cast<uint8_t>(impl->_hash_algorithm ==
				      static_cast<uint32_t>(
					      BloomHashAlgorithm::JHASH)),
		 impl->bit_array.data() };
}

StackTraceMap stack_trace_abi(stack_trace_map_data *impl)
{
	return { impl->max_entries, impl->max_stack_entries, impl->pool_size,
		 impl->max_stack_entries + 1, impl->buckets.data(),
		 impl->slots.data(), &impl->free_head };
}

// The seven GPU map types whose implementation lives in the NVIDIA attach
// backend. They cross into it through the direct weak hooks in
// bpftime_gpu_hooks.hpp rather than a registered ops table; every other
// non-builtin type stays a third-party extension behind the external-map
// opt-in.
static inline bool is_gpu_map_type(bpf_map_type type) noexcept
{
	switch (type) {
	case BPF_MAP_TYPE_GPU_HASH_MAP:
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case BPF_MAP_TYPE_GPU_RINGBUF_MAP:
	case BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
	case BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
		return true;
	default:
		return false;
	}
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

bpftime_map_ops global_map_ops_table[(int)BPF_MAP_TYPE_MAX] = {
	{ 0 }
};

namespace {
// The four libbpf-backed kernel-user map families whose implementation moved
// to attach/kernel_user_map_impl. The runtime reaches them only through the
// weak entry points below, never by naming their concrete classes.
bool is_kernel_user_map_type(bpf_map_type t) noexcept
{
	return t == BPF_MAP_TYPE_KERNEL_USER_ARRAY ||
	       t == BPF_MAP_TYPE_KERNEL_USER_HASH ||
	       t == BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY ||
	       t == BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY;
}
} // namespace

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
	if (kind == array_map_kind::PLAIN)
		return bpftime_runtime_rs_array_lookup(data.get(), value_size,
						       max_entries, key);
	if (!from_syscall && kind == array_map_kind::PER_CPU)
		return bpftime_runtime_rs_percpu_lookup(
			data.get(), (size_t(value_size) + 7) & ~size_t(7),
			max_entries, slots, key, my_sched_getcpu(), err);
	if (from_syscall && (kind == array_map_kind::PER_CPU ||
			     kind == array_map_kind::MAP_OF_MAPS)) {
		void *p = bpftime_runtime_rs_array_elem_lookup_userspace(
			data.get(), uint32_t(kind), value_size, max_entries,
			ncpu, slots, key);
		if (!p || kind == array_map_kind::PER_CPU)
			return p;
		tl_map_in_map_fd_snapshot = __atomic_load_n(
			static_cast<int *>(p), __ATOMIC_RELAXED);
		return &tl_map_in_map_fd_snapshot;
	}
	thread_local int32_t fd;
	return bpftime_runtime_rs_array_elem_lookup(
		data.get(), uint32_t(kind), value_size, max_entries, ncpu,
		slots, key, 0,
		kind == array_map_kind::PROG_ARRAY ? &fd : nullptr, err,
		bpftime_is_prog_fd, native_bpf_syscall);
}

long array_map_impl::elem_update(const void *key, const void *value,
				 uint64_t flags, bool from_syscall)
{
	if (kind == array_map_kind::PLAIN)
		return bpftime_runtime_rs_array_update(
			data.get(), value_size, max_entries, key, value, flags);
	if (kind == array_map_kind::PER_CPU) {
		if (from_syscall)
			return bpftime_runtime_rs_array_elem_update_userspace(
				data.get(), uint32_t(kind), value_size,
				max_entries,
				ncpu, slots, key, value, flags);
		return bpftime_runtime_rs_percpu_update(
			data.get(), (size_t(value_size) + 7) & ~size_t(7),
			max_entries, slots, key, value, value_size, flags,
			my_sched_getcpu());
	}
	return bpftime_runtime_rs_array_elem_update(
		data.get(), uint32_t(kind), value_size, max_entries, ncpu,
		slots, key, value, flags, 0, bpftime_is_prog_fd,
		bpftime_bump_async_prog_array_gen, native_bpf_syscall);
}

long array_map_impl::elem_delete(const void *key)
{
	return bpftime_runtime_rs_array_elem_delete(
		data.get(), uint32_t(kind), value_size, max_entries, ncpu,
		slots, key, bpftime_bump_async_prog_array_gen);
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
	return bpftime_rs_percpu_hash_lookup(data.get(), value_size, key,
					my_sched_getcpu(), slots, err);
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
	uint8_t scratch[256];
	return bpftime_rs_hash_get_next_key(data.get(), key, next_key, scratch,
					    sizeof(scratch));
}

uint32_t bpf_map_handler::get_userspace_value_size() const
{
	auto result = attr.value_size;
	if (is_percpu_map_type(type)) {
		// Syscall layout: per-CPU value rounded up to 8 bytes.
		auto *ptr = map_impl_ptr.get();
		result = ((attr.value_size + 7U) & ~7U) *
			 (type == BPF_MAP_TYPE_PERCPU_ARRAY ?
				  static_cast<array_map_impl *>(ptr)->ncpu :
				  static_cast<hash_map_impl *>(ptr)->ncpu);
	}
	if (type == BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP ||
	    type == BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP) {
		// The GPU backend sizes each key from the thread count resolved
		// via BPFTIME_MAP_GPU_THREAD_COUNT, which the raw map attribute
		// does not carry, so read the built count back through the weak
		// hook. It returns 0 only in a CPU-only build where these maps
		// cannot exist; use the attribute there so a zero never wins.
		const auto threads = bpftime_gpu_map_thread_count(id);
		result *= threads ? threads : attr.gpu_thread_count;
	}
	return result;
}

std::optional<array_map_impl *> bpf_map_handler::try_get_array_map_impl() const
{
	if (type != BPF_MAP_TYPE_ARRAY)
		return {};
	return static_cast<array_map_impl *>(map_impl_ptr.get());
}
const void *bpf_map_handler::map_lookup_elem(const void *key, bool from_syscall,
					     int *err_out) const
{
	if (syscall_denied_by_flags(attr.flags, from_syscall, BPF_F_WRONLY)) {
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
		tl_map_in_map_fd_snapshot = inner;
		return &tl_map_in_map_fd_snapshot;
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
	case BPF_MAP_TYPE_QUEUE: {
		auto *q = static_cast<queue_stack_map_data *>(ptr);
		return with_robust_shm_lock(
			true, from_syscall, q->lock,
			[&]() -> void * {
				auto h = queue_stack_abi(q, type);
				return bpftime_rs_queue_stack_lookup(&h);
			},
			"queue_stack_map");
	}
	case BPF_MAP_TYPE_STACK_TRACE: {
		if (!key)
			return nullptr;
		auto h = stack_trace_abi(
			static_cast<stack_trace_map_data *>(ptr));
		return bpftime_rs_stacktrace_lookup(
			&h, *static_cast<const uint32_t *>(key));
	}
	case BPF_MAP_TYPE_BLOOM_FILTER:
		break;
	default:
		if (is_kernel_user_map_type(type))
			return bpftime_kernel_user_map_lookup((int)type, ptr,
							      key);
		if (is_gpu_map_type(type))
			return bpftime_gpu_map_lookup(id, key, from_syscall);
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
	if (!is_percpu_map_type(type))
		return nullptr;
	if (backend == BPF_MAP_TYPE_ARRAY) {
		auto *a = static_cast<array_map_impl *>(ptr);
		return bpftime_runtime_rs_array_elem_lookup_on_cpu(
			a->data.get(), uint32_t(a->kind), a->value_size,
			a->max_entries, a->ncpu, a->slots, key, cpu);
	}
	auto *h = static_cast<hash_map_impl *>(ptr);
	return bpftime_rs_percpu_hash_lookup(h->data.get(), h->value_size,
					     key, cpu, h->ncpu, nullptr);
}

long bpf_map_handler::map_update_elem(const void *key, const void *value,
				      uint64_t flags, bool from_syscall) const
{
	if (syscall_denied_by_flags(attr.flags, from_syscall, BPF_F_RDONLY))
		return -EPERM;
	if (!from_syscall && is_map_in_map_type(type))
		return -EINVAL;
	auto *ptr = map_impl_ptr.get();
	if (backend == BPF_MAP_TYPE_ARRAY) [[likely]]
		return static_cast<array_map_impl *>(ptr)->elem_update(
			key, value, flags, from_syscall);
	switch (backend) {
	case BPF_MAP_TYPE_HASH:
		return static_cast<hash_map_impl *>(ptr)->elem_update(
			key, value, flags, from_syscall);
	case BPF_MAP_TYPE_LPM_TRIE: {
		auto *trie = static_cast<lpm_trie_storage *>(ptr);
		return with_robust_shm_lock(
			true, from_syscall, trie->write_lock,
			[&]() -> long {
				return bpftime_runtime_rs_lpm_update(
					trie->pool.data(), key, value, flags);
			},
			"lpm_trie");
	}
	case BPF_MAP_TYPE_STACK_TRACE:
		return -ENOTSUP;
	case BPF_MAP_TYPE_QUEUE:
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return map_push_elem(value, flags, from_syscall);
	default:
		if (is_kernel_user_map_type(type))
			return bpftime_kernel_user_map_update(
				(int)type, ptr, key, value, flags);
		if (is_gpu_map_type(type))
			return bpftime_gpu_map_update(id, key, value, flags,
						      from_syscall);
		if (auto fn = global_map_ops_table[(int)type].elem_update)
			return fn(id, key, value, flags, from_syscall);
		return -EOPNOTSUPP;
	}
}

int bpf_map_handler::bpf_map_get_next_key(const void *key, void *next_key,
					  bool from_syscall) const
{
	if (syscall_denied_by_flags(attr.flags, from_syscall, BPF_F_WRONLY))
		return -EPERM;
	auto *ptr = map_impl_ptr.get();
	switch (backend) {
	case BPF_MAP_TYPE_ARRAY:
#if !__linux__ && defined(BPFTIME_BUILD_WITH_LIBBPF)
		// Non-Linux prog arrays historically use the extension table.
		if (type == BPF_MAP_TYPE_PROG_ARRAY)
			break;
#endif
		// Dense iteration depends only on the number of entries.
		return bpftime_runtime_rs_array_next_key(
			nullptr, 0, 0, attr.max_ents, 0, 0, key, next_key);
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
		auto h = stack_trace_abi(
			static_cast<stack_trace_map_data *>(ptr));
		return bpftime_rs_stacktrace_next_key(
			&h, static_cast<const uint32_t *>(key),
			static_cast<uint32_t *>(next_key));
	}
	case BPF_MAP_TYPE_QUEUE:
		return -EINVAL;
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return -EOPNOTSUPP;
	default:
		if (is_kernel_user_map_type(type))
			return bpftime_kernel_user_map_next_key(
				(int)type, ptr, key, next_key);
		if (is_gpu_map_type(type))
			return bpftime_gpu_map_next_key(id, key, next_key,
							from_syscall);
	}
	if (auto fn = global_map_ops_table[(int)type].map_get_next_key)
		return fn(id, key, next_key, from_syscall);
	return -EOPNOTSUPP;
}

long bpf_map_handler::map_delete_elem(const void *key, bool from_syscall) const
{
	return remove_elem(key, nullptr, false, from_syscall);
}

long bpf_map_handler::map_lookup_and_delete_elem(const void *key, void *value,
						 bool from_syscall) const
{
	return remove_elem(key, value, true, from_syscall);
}

long bpf_map_handler::remove_elem(const void *key, void *out, bool take,
				  bool from_syscall) const
{
	const auto denied = take ? BPF_F_RDONLY | BPF_F_WRONLY : BPF_F_RDONLY;
	if (syscall_denied_by_flags(attr.flags, from_syscall, denied))
		return -EPERM;
	if (take) {
		if (backend == BPF_MAP_TYPE_QUEUE)
			return map_pop_elem(out, from_syscall);
		if (backend != BPF_MAP_TYPE_STACK_TRACE) {
			if (backend != BPF_MAP_TYPE_HASH ||
			    type == BPF_MAP_TYPE_HASH_OF_MAPS)
				return -ENOTSUP;
			if (!out)
				return -EINVAL;
		}
	} else if (!from_syscall && is_map_in_map_type(type)) {
		return -EINVAL;
	}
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
		auto h = stack_trace_abi(
			static_cast<stack_trace_map_data *>(ptr));
		return bpftime_rs_stacktrace_remove(
			&h, *static_cast<const uint32_t *>(key),
			static_cast<uint64_t *>(out));
	}
	case BPF_MAP_TYPE_QUEUE:
		return -EINVAL;
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return -EOPNOTSUPP;
	case BPF_MAP_TYPE_LPM_TRIE: {
		auto *trie = static_cast<lpm_trie_storage *>(ptr);
		return with_robust_shm_lock(
			true, from_syscall, trie->write_lock,
			[&]() -> long {
				return bpftime_runtime_rs_lpm_delete(
					trie->pool.data(), key);
			},
			"lpm_trie");
	}
	default:
		if (is_kernel_user_map_type(type))
			return bpftime_kernel_user_map_delete((int)type, ptr,
							      key);
		if (is_gpu_map_type(type))
			return bpftime_gpu_map_delete(id, key, from_syscall);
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

bloom_filter_map_data::bloom_filter_map_data(
	managed_shared_memory &memory, uint32_t value_size, uint32_t max_entries,
	uint32_t nr_hashes, BloomHashAlgorithm algorithm)
	: _value_size(value_size), _max_entries(max_entries),
	  _nr_hashes(nr_hashes), _hash_algorithm(static_cast<uint32_t>(algorithm)),
	  _hash_seed(generate_bloom_seed()),
	  bit_array(memory.get_segment_manager())
{
	uint64_t bits = bpftime_rs_bloom_bits_needed(max_entries, nr_hashes);
	_bit_array_mask = static_cast<uint32_t>(bits - 1);
	bit_array.resize(static_cast<size_t>((bits + 7) / 8));
}

stack_trace_map_data::stack_trace_map_data(managed_shared_memory &memory,
					   uint32_t key_size, uint32_t value_size, uint32_t max_entries_)
	: buckets(memory.get_segment_manager()),
	  slots(memory.get_segment_manager())
{
	if (key_size != sizeof(uint32_t) || value_size % sizeof(uint64_t) != 0 ||
	    max_entries_ == 0 || max_entries_ > UINT32_MAX - 64)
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

int bpf_map_handler::map_init(managed_shared_memory &memory)
{
	if (map_impl_ptr)
		return 0;
	if (static_cast<unsigned>(type) >=
	    static_cast<unsigned>(BPF_MAP_TYPE_MAX))
		return -EOPNOTSUPP;
	const auto key_size = attr.key_size, value_size = attr.value_size;
	const auto max_entries = attr.max_ents;
	const auto page = type == BPF_MAP_TYPE_LRU_PERCPU_HASH ? getpagesize()
							       : 0;
	const auto plan = bpftime_rs_map_plan((int)type, key_size, value_size,
					      max_entries, attr.flags,
					      attr.map_extra, page);
	if (plan.backend < 0)
		return plan.backend;
	backend = bpf_map_type(plan.backend);
	const auto make_impl = [&]<typename T>(auto &&...args) {
		auto *impl =
			shm_construct<T>(memory, anonymous_instance,
					 std::forward<decltype(args)>(args)...);
		if constexpr (std::is_same_v<T, hash_map_impl> ||
			      std::is_same_v<T, array_map_impl>) {
			// Empty arrays have always exposed a null backing pointer.
			if (!impl->data && (std::is_same_v<T, hash_map_impl> ||
					    (max_entries && value_size))) {
				memory.destroy_ptr(impl);
				return -E2BIG;
			}
		}
		install_external_map_impl(impl, memory);
		return 0;
	};

	switch (backend) {
	case BPF_MAP_TYPE_HASH:
		return make_impl.template operator()<hash_map_impl>(
			memory, max_entries, key_size, value_size,
			plan.lru, plan.ncpu, plan.slots);
	case BPF_MAP_TYPE_ARRAY:
		return make_impl.template operator()<array_map_impl>(
			memory, array_map_kind(plan.array_kind), value_size,
			max_entries, plan.ncpu, plan.slots);
	case BPF_MAP_TYPE_RINGBUF:
		return make_impl.template operator()<ringbuf_map_impl>(
			max_entries, memory);
	case BPF_MAP_TYPE_QUEUE:
		return make_impl.template operator()<queue_stack_map_data>(
			memory, value_size, max_entries);
	case BPF_MAP_TYPE_BLOOM_FILTER:
		return make_impl.template operator()<bloom_filter_map_data>(
			memory, value_size, max_entries, plan.hashes,
			BloomHashAlgorithm::JHASH);
	case BPF_MAP_TYPE_STACK_TRACE:
		return make_impl.template operator()<stack_trace_map_data>(
			memory, key_size, value_size, max_entries);
	case BPF_MAP_TYPE_LPM_TRIE:
		return make_impl.template operator()<lpm_trie_storage>(
			shm_init_ctx(memory), key_size, value_size, max_entries);
	default:
		if (is_kernel_user_map_type(type)) {
			int rc = 0;
			void *raw = bpftime_kernel_user_map_alloc(
				id, name, attr, memory, &rc);
			if (raw)
				install_external_map_impl(raw, memory);
			return raw ? 0 : rc;
		}
		if (is_gpu_map_type(type))
			return bpftime_gpu_map_alloc(id, name, &attr);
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
	return retain_impl(memory, static_cast<hash_map_impl *>(map_impl_ptr.get()));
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
	default:
		if (is_kernel_user_map_type(type))
			bpftime_kernel_user_map_free((int)type, impl, memory);
		else if (is_gpu_map_type(type))
			bpftime_gpu_map_free(id);
		else if (auto fn = global_map_ops_table[(int)type].map_free)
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
	if (syscall_denied_by_flags(attr.flags, from_syscall, BPF_F_RDONLY))
		return -EPERM;
	if (type == BPF_MAP_TYPE_BLOOM_FILTER) {
		auto h = bloom_abi(static_cast<bloom_filter_map_data *>(
			map_impl_ptr.get()));
		return bpftime_rs_bloom_push(&h, value, flags);
	}
	if (backend != BPF_MAP_TYPE_QUEUE)
		return -ENOTSUP;
	auto *impl = static_cast<queue_stack_map_data *>(map_impl_ptr.get());
	return with_robust_shm_lock(
		true, from_syscall, impl->lock,
		[&]() -> long {
			auto h = queue_stack_abi(impl, type);
			return bpftime_rs_queue_stack_push(&h, value, flags);
		},
		"queue_stack_map");
}

long bpf_map_handler::map_pop_elem(void *value, bool from_syscall) const
{
	return read_elem(value, true, from_syscall);
}

long bpf_map_handler::map_peek_elem(void *value, bool from_syscall) const
{
	return read_elem(value, false, from_syscall);
}

long bpf_map_handler::read_elem(void *value, bool pop, bool from_syscall) const
{
	const auto denied = pop ? BPF_F_RDONLY | BPF_F_WRONLY : BPF_F_WRONLY;
	if (syscall_denied_by_flags(attr.flags, from_syscall, denied))
		return -EPERM;
	if (!pop && backend == BPF_MAP_TYPE_BLOOM_FILTER) {
		auto h = bloom_abi(static_cast<bloom_filter_map_data *>(
			map_impl_ptr.get()));
		return bpftime_rs_bloom_peek(&h, value);
	}
	if (backend != BPF_MAP_TYPE_QUEUE)
		return -ENOTSUP;
	if (!value)
		return -EINVAL;
	auto *impl = static_cast<queue_stack_map_data *>(map_impl_ptr.get());
	return with_robust_shm_lock(
		true, from_syscall, impl->lock,
		[&]() -> long {
			auto h = queue_stack_abi(impl, type);
			return bpftime_rs_queue_stack_read(&h, value, pop);
		},
		"queue_stack_map");
}
} // namespace bpftime

// Keep the original C++ registration symbol for existing clients.
extern "C" int bpftime_register_map_ops(int type, bpftime::bpftime_map_ops *ops)
{
	return bpftime::bpftime_register_map_ops(type, ops);
}
