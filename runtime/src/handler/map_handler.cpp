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
#include <bpf_map/userspace/array_map.hpp>
#include <bpf_map/userspace/fix_hash_map.hpp>
#include <bpf_map/userspace/ringbuf_map.hpp>
#include <unistd.h>

namespace bpftime
{
using boost::interprocess::managed_shared_memory;

namespace {
#if defined(__GNUC__) || defined(__clang__)
#define BPFTIME_ALWAYS_INLINE __attribute__((always_inline))
#else
#define BPFTIME_ALWAYS_INLINE
#endif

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
	return type == bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY ||
	       type == bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH ||
	       type == bpf_map_type::BPF_MAP_TYPE_LRU_PERCPU_HASH;
}

static inline bool is_map_in_map_type(bpf_map_type type) noexcept
{
	return type == bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS ||
	       type == bpf_map_type::BPF_MAP_TYPE_HASH_OF_MAPS;
}

static inline int percpu_ncpu(bpf_map_type type, void *ptr)
{
	if (type == bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY)
		return static_cast<array_map_impl *>(ptr)->getncpu();
	if (type == bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH)
		return static_cast<hash_map_impl *>(ptr)->getncpu();
	return static_cast<lru_hash_map_impl *>(ptr)->getncpu();
}

template <typename T>
constexpr bool is_hash_family_v =
	std::is_same_v<T, hash_map_impl> ||
	std::is_same_v<T, lru_hash_map_impl>;

// Built-in map operations synchronize in the backend or on shared storage.
// The handler lock is used by the GPU backend only.
template <typename Fn, typename Fallback>
BPFTIME_ALWAYS_INLINE inline decltype(auto)
visit_map_impl(bpf_map_type type, void *ptr, Fn &&fn, Fallback &&on_default)
{
	switch (type) {
	case bpf_map_type::BPF_MAP_TYPE_HASH:
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH:
		return fn(static_cast<hash_map_impl *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_ARRAY:
		[[likely]] return fn(static_cast<array_map_impl *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS:
		return fn(static_cast<array_map_impl *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_STACK_TRACE:
		return fn(static_cast<stack_trace_map_data *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_QUEUE:
	case bpf_map_type::BPF_MAP_TYPE_STACK:
		return fn(static_cast<queue_stack_map_data *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER:
		return fn(static_cast<bloom_filter_map_data *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_LRU_HASH:
	case bpf_map_type::BPF_MAP_TYPE_LRU_PERCPU_HASH:
		return fn(static_cast<lru_hash_map_impl *>(ptr));
	case bpf_map_type::BPF_MAP_TYPE_HASH_OF_MAPS:
		return fn(static_cast<hash_map_of_maps_impl *>(ptr));
	default:
		return on_default();
	}
}

// Shared error path for operations a map type does not implement.
BPFTIME_ALWAYS_INLINE inline long unsupported_map_op(bpf_map_type type,
						     const char *operation)
{
	SPDLOG_ERROR("{} not supported for map type: {}", operation, (int)type);
	return -ENOTSUP;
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
	return { static_cast<uint8_t>(type == bpf_map_type::BPF_MAP_TYPE_STACK),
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
	case bpf_map_type::BPF_MAP_TYPE_GPU_HASH_MAP:
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_RINGBUF_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP:
	case bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP:
	case bpf_map_type::BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP:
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

bpftime_map_ops global_map_ops_table[(int)bpf_map_type::BPF_MAP_TYPE_MAX] = {
	{ 0 }
};

namespace {
// The four libbpf-backed kernel-user map families whose implementation moved
// to attach/kernel_user_map_impl. The runtime reaches them only through the
// weak entry points below, never by naming their concrete classes.
bool is_kernel_user_map_type(bpf_map_type t) noexcept
{
	return t == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY ||
	       t == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_HASH ||
	       t == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY ||
	       t == bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY;
}
} // namespace

uint32_t bpf_map_handler::get_value_size() const
{
	return value_size;
}

uint32_t bpf_map_handler::get_userspace_value_size() const
{
	auto result = value_size;
	if (is_percpu_map_type(type)) {
		// Syscall layout: per-CPU value rounded up to 8 bytes.
		result = ((value_size + 7U) & ~7U) *
			 percpu_ncpu(type, map_impl_ptr.get());
	}
	if (type == bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP ||
	    type == bpf_map_type::BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP) {
		// The GPU backend sizes each key from the thread count resolved
		// via BPFTIME_MAP_GPU_THREAD_COUNT, which the raw map attribute
		// does not carry, so read the built count back through the weak
		// hook. It returns 0 only in a CPU-only build where these maps
		// cannot exist; use the attribute there so a zero never wins.
		if (uint64_t threads = bpftime_gpu_map_thread_count(id);
		    threads)
			result *= threads;
		else
			result *= attr.gpu_thread_count;
		SPDLOG_DEBUG(
			"Value size of BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP/HOST is {}",
			result);
		return result;
	}
	return result;
}

std::optional<ringbuf_map_impl *>
bpf_map_handler::try_get_ringbuf_map_impl() const
{
	if (type != bpf_map_type::BPF_MAP_TYPE_RINGBUF)
		return {};
	return static_cast<ringbuf_map_impl *>(map_impl_ptr.get());
}

std::optional<array_map_impl *> bpf_map_handler::try_get_array_map_impl() const
{
	if (type != bpf_map_type::BPF_MAP_TYPE_ARRAY)
		return {};
	return static_cast<array_map_impl *>(map_impl_ptr.get());
}
const void *bpf_map_handler::map_lookup_elem(const void *key, bool from_syscall,
					     int *err_out) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall, BPF_F_WRONLY)) {
		if (err_out)
			*err_out = -EPERM;
		return nullptr;
	}
	if (is_kernel_user_map_type(type))
		return bpftime_kernel_user_map_lookup((int)type,
						     map_impl_ptr.get(), key);
	// LPM lookups stay lock-free; account a Rust-side retry exhaustion as
	// a trylock skip, exactly like the previous implementation.
	if (type == bpf_map_type::BPF_MAP_TYPE_LPM_TRIE) {
		int err = 0;
		void *value = bpftime_runtime_rs_lpm_lookup(
			static_cast<lpm_trie_storage *>(map_impl_ptr.get())
				->pool.data(),
			key, &err);
		if (value == nullptr && err == -EBUSY)
			shm_trylock_skips.fetch_add(1, std::memory_order_relaxed);
		if (err_out)
			*err_out = err;
		return value;
	}
	return visit_map_impl(
		type, map_impl_ptr.get(),
		[&]<typename T>(T *impl) -> const void * {
			if constexpr (std::is_same_v<T, queue_stack_map_data>) {
				return with_robust_shm_lock(
					true, from_syscall, impl->lock,
					[&]() -> void * {
						auto h = queue_stack_abi(impl,
									 type);
						return bpftime_rs_queue_stack_lookup(
							&h);
					},
					"queue_stack_map");
			} else if constexpr (std::is_same_v<
						     T, bloom_filter_map_data>) {
				if (err_out)
					*err_out = -EOPNOTSUPP;
				return nullptr;
			} else if constexpr (std::is_same_v<
						     T, stack_trace_map_data>) {
				if (!key)
					return nullptr;
				auto h = stack_trace_abi(impl);
				return bpftime_rs_stacktrace_lookup(
					&h,
					*static_cast<const uint32_t *>(key));
			} else {
				if constexpr (!std::is_same_v<
						      T, hash_map_of_maps_impl>) {
					if (from_syscall &&
					    is_percpu_map_type(type))
						return impl
							->elem_lookup_userspace(
								key);
					if (!is_map_in_map_type(type))
						return impl->elem_lookup(
							key, err_out);
				}
				if (!from_syscall)
					return impl->elem_lookup(key);
				// Snapshot stable array slots or
				// generation-checked hash ids.
				auto *stored = static_cast<const int *>(
					impl->elem_lookup_userspace(key));
				if (!stored)
					return nullptr;
				tl_map_in_map_fd_snapshot = __atomic_load_n(
					stored, __ATOMIC_RELAXED);
				return &tl_map_in_map_fd_snapshot;
			}
		},
		[&]() -> const void * {
			if (is_gpu_map_type(type))
				return bpftime_gpu_map_lookup(id, key,
							      from_syscall);
			auto func_ptr =
				global_map_ops_table[(int)type].elem_lookup;
			if (func_ptr)
				return func_ptr(id, key, from_syscall);
			SPDLOG_ERROR("[elem_lookup] Unsupported map type: {}",
				     (int)type);
			if (err_out)
				*err_out = -EOPNOTSUPP;
			return nullptr;
		});
}

const void *bpf_map_handler::map_lookup_percpu_elem(const void *key,
						    uint32_t cpu) const
{
	if (!is_percpu_map_type(type))
		return nullptr;
	void *ptr = map_impl_ptr.get();
	if (type == bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY)
		return static_cast<array_map_impl *>(ptr)
			->elem_lookup_on_cpu(key, cpu);
	if (type == bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH)
		return static_cast<hash_map_impl *>(ptr)
			->elem_lookup_on_cpu(key, cpu);
	return static_cast<lru_hash_map_impl *>(ptr)
		->elem_lookup_on_cpu(key, cpu);
}

long bpf_map_handler::map_update_elem(const void *key, const void *value,
				      uint64_t flags, bool from_syscall) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall, BPF_F_RDONLY))
		return -EPERM;
	if (is_kernel_user_map_type(type))
		return bpftime_kernel_user_map_update(
			(int)type, map_impl_ptr.get(), key, value, flags);
	// LPM writers serialize on the storage's recovering robust lock; a
	// dead writer is recovered instead of poisoning future operations.
	if (type == bpf_map_type::BPF_MAP_TYPE_LPM_TRIE) {
		auto *storage =
			static_cast<lpm_trie_storage *>(map_impl_ptr.get());
		return with_robust_shm_lock(
			true, from_syscall, storage->write_lock,
			[&]() -> long {
				return bpftime_runtime_rs_lpm_update(
					storage->pool.data(), key, value, flags);
			},
			"lpm_trie");
	}
	return visit_map_impl(
		type, map_impl_ptr.get(),
		[&]<typename T>(T *impl) -> long {
			if constexpr (std::is_same_v<T, stack_trace_map_data>) {
				SPDLOG_ERROR(
					"You can't update a stack trace map");
				return -ENOTSUP;
			} else if constexpr (std::is_same_v<
						     T, queue_stack_map_data> ||
					     std::is_same_v<
						     T, bloom_filter_map_data>) {
				return map_push_elem(value, flags,
						     from_syscall);
			} else {
				if (is_map_in_map_type(type) && !from_syscall)
					return -EINVAL;
				if constexpr (!std::is_same_v<
						      T, hash_map_of_maps_impl>) {
					if (from_syscall &&
					    is_percpu_map_type(type))
						return impl
							->elem_update_userspace(
								key, value,
								flags);
				}
				if constexpr (is_hash_family_v<T>)
					return impl->elem_update(key, value,
								 flags,
								 from_syscall);
				else
					return impl->elem_update(key, value,
								 flags);
			}
		},
		[&]() -> long {
			if (is_gpu_map_type(type))
				return bpftime_gpu_map_update(id, key, value,
							      flags,
							      from_syscall);
			auto func_ptr =
				global_map_ops_table[(int)type].elem_update;
			if (func_ptr)
				return func_ptr(id, key, value, flags,
						from_syscall);
			SPDLOG_ERROR(
				"[map_update_elem] Unsupported map type: {}",
				(int)type);
			return -EOPNOTSUPP;
		});
}

int bpf_map_handler::bpf_map_get_next_key(const void *key, void *next_key,
					  bool from_syscall) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall, BPF_F_WRONLY))
		return -EPERM;
	if (is_kernel_user_map_type(type))
		return bpftime_kernel_user_map_next_key((int)type,
						       map_impl_ptr.get(), key,
						       next_key);
#if !__linux__ && defined(BPFTIME_BUILD_WITH_LIBBPF)
	// On non-Linux builds the prog-array case historically took the
	// extension-table/default path instead of dispatching to its impl.
	// Kernel-user maps are a Linux-only attach library now, so they are
	// never registered off Linux and reach the ordinary fallback below.
	if (type == bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY) {
		auto func_ptr =
			global_map_ops_table[(int)type].map_get_next_key;
		if (func_ptr)
			return func_ptr(id, key, next_key, from_syscall);
		SPDLOG_ERROR(
			"[bpf_map_get_next_key] Unsupported map type: {}",
			(int)type);
		return -EOPNOTSUPP;
	}
#endif
	// LPM iteration is a lock-free first-key read straight from Rust.
	if (type == bpf_map_type::BPF_MAP_TYPE_LPM_TRIE)
		return bpftime_runtime_rs_lpm_next_key(
			static_cast<lpm_trie_storage *>(map_impl_ptr.get())
				->pool.data(),
			key, next_key);
	return visit_map_impl(
		type, map_impl_ptr.get(),
		[&]<typename T>(T *impl) -> int {
			if constexpr (std::is_same_v<T, stack_trace_map_data>) {
				if (!next_key)
					return -EINVAL;
				auto h = stack_trace_abi(impl);
				return bpftime_rs_stacktrace_next_key(
					&h, static_cast<const uint32_t *>(key),
					static_cast<uint32_t *>(next_key));
			} else if constexpr (std::is_same_v<
						     T, queue_stack_map_data>) {
				return -EINVAL;
			} else if constexpr (std::is_same_v<
						     T, bloom_filter_map_data>) {
				return -EOPNOTSUPP;
			} else {
				return impl->map_get_next_key(key, next_key);
			}
		},
		[&]() -> int {
			if (is_gpu_map_type(type))
				return bpftime_gpu_map_next_key(
					id, key, next_key, from_syscall);
			auto func_ptr =
				global_map_ops_table[(int)type]
					.map_get_next_key;
			if (func_ptr)
				return func_ptr(id, key, next_key,
						from_syscall);
			SPDLOG_ERROR(
				"[bpf_map_get_next_key] Unsupported map type: {}",
				(int)type);
			return -EOPNOTSUPP;
		});
}

long bpf_map_handler::map_delete_elem(const void *key, bool from_syscall) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall, BPF_F_RDONLY))
		return -EPERM;
	if (is_kernel_user_map_type(type))
		return bpftime_kernel_user_map_delete((int)type,
						     map_impl_ptr.get(), key);
	// LPM deletes take the same recovering writer lock.
	if (type == bpf_map_type::BPF_MAP_TYPE_LPM_TRIE) {
		auto *storage =
			static_cast<lpm_trie_storage *>(map_impl_ptr.get());
		return with_robust_shm_lock(
			true, from_syscall, storage->write_lock,
			[&]() -> long {
				return bpftime_runtime_rs_lpm_delete(
					storage->pool.data(), key);
			},
			"lpm_trie");
	}
	return visit_map_impl(
		type, map_impl_ptr.get(),
		[&]<typename T>(T *impl) -> long {
			if (is_map_in_map_type(type) && !from_syscall)
				return -EINVAL;
			if constexpr (std::is_same_v<T, stack_trace_map_data>) {
				if (!key)
					return -EINVAL;
				auto h = stack_trace_abi(impl);
				return bpftime_rs_stacktrace_remove(
					&h, *static_cast<const uint32_t *>(key),
					nullptr);
			} else if constexpr (std::is_same_v<
						     T, queue_stack_map_data>) {
				// Queue and stack elements leave only through
				// pop.
				return -EINVAL;
			} else if constexpr (std::is_same_v<
						     T, bloom_filter_map_data>) {
				return -EOPNOTSUPP;
			} else if constexpr (is_hash_family_v<T>) {
				if (from_syscall && is_percpu_map_type(type))
					return impl->elem_delete_userspace(key);
				return impl->elem_delete(key, from_syscall);
			} else {
				return impl->elem_delete(key);
			}
		},
		[&]() -> long {
			if (is_gpu_map_type(type))
				return bpftime_gpu_map_delete(id, key,
							      from_syscall);
			auto func_ptr =
				global_map_ops_table[(int)type].elem_delete;
			if (func_ptr)
				return func_ptr(id, key, from_syscall);
			SPDLOG_ERROR(
				"[bpf_map_delete_elem] Unsupported map type: {}",
				(int)type);
			return -EOPNOTSUPP;
		});
}

queue_stack_map_data::queue_stack_map_data(
	managed_shared_memory &memory, uint32_t value_size, uint32_t max_entries)
	: _value_size(value_size), _max_entries(max_entries),
	  data(size_t(value_size) * max_entries, 0, memory.get_segment_manager())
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
	bit_array.resize(static_cast<size_t>((bits + 7) / 8), 0);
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
	if (bpftime_rs_stacktrace_layout(max_entries_, max_stack_entries, &pool_size, &stride, &slots_bytes) != 1)
		return;
	max_entries = max_entries_;
	buckets.resize(max_entries, UINT32_MAX);
	slots.resize(size_t(pool_size) * stride, 0);
	auto h = stack_trace_abi(this);
	bpftime_rs_stacktrace_init(&h);
}

int bpf_map_handler::map_init(managed_shared_memory &memory)
{

	if (map_impl_ptr.get() != nullptr) {
		return 0;
	}

	const auto init_refcnt = [&]() {
		if (map_refcnt_ptr.get() == nullptr) {
			map_refcnt_ptr = shm_construct<map_refcount_t>(
				memory, boost::interprocess::anonymous_instance,
				1);
		} else {
			map_refcnt_ptr->store(1, std::memory_order_relaxed);
		}
	};

	const auto make_impl = [&]<typename T>(auto &&...args) {
		map_impl_ptr = shm_construct<T>(
			memory, boost::interprocess::anonymous_instance,
			std::forward<decltype(args)>(args)...);
		init_refcnt();
		return 0;
	};

	const uint32_t runtime_ncpu = bpftime_possible_cpus();
	const uint32_t runtime_slots = bpftime_vcpu_slot_count();

	switch (type) {
	case bpf_map_type::BPF_MAP_TYPE_HASH:
		return make_impl.template operator()<hash_map_impl>(
			memory, max_entries, key_size, value_size);
	case bpf_map_type::BPF_MAP_TYPE_ARRAY:
		return make_impl.template operator()<array_map_impl>(
			memory, value_size, max_entries);
	case bpf_map_type::BPF_MAP_TYPE_RINGBUF: {
		if (max_entries == 0 || (max_entries & (max_entries - 1)) != 0) {
			SPDLOG_ERROR(
				"Failed to create ringbuf map, max_entries must be a power of 2, current: {}",
				max_entries);
			return -EINVAL;
		}
		return make_impl.template operator()<ringbuf_map_impl>(
			max_entries, memory);
	}
	case bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_PROG_ARRAY:
		if (key_size != 4 || value_size != 4)
			return -EINVAL;
		return make_impl.template operator()<array_map_impl>(
			type == bpf_map_type::BPF_MAP_TYPE_PERF_EVENT_ARRAY ?
				array_map_kind::PERF_EVENT :
				array_map_kind::PROG_ARRAY,
			memory, max_entries);
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_ARRAY:
		return make_impl.template operator()<array_map_impl>(
			memory, value_size, max_entries, runtime_ncpu,
			runtime_slots);
	case bpf_map_type::BPF_MAP_TYPE_PERCPU_HASH:
		return make_impl.template operator()<hash_map_impl>(
			memory, per_cpu_hash_tag{}, key_size, value_size,
			max_entries, runtime_ncpu, runtime_slots);
	case bpf_map_type::BPF_MAP_TYPE_LRU_PERCPU_HASH: {
		const uint64_t allowed = BPF_F_NO_PREALLOC | BPF_F_NO_COMMON_LRU |
			BPF_F_NUMA_NODE | BPF_F_ZERO_SEED | BPF_F_RDONLY | BPF_F_WRONLY |
			BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG;
		if ((flags & ~allowed) ||
		    (flags & (BPF_F_RDONLY | BPF_F_WRONLY)) ==
			(BPF_F_RDONLY | BPF_F_WRONLY) ||
		    (flags & (BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG)) ==
			(BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG))
			return -EINVAL;
		// hashtab.c returns the kernel-internal ENOTSUPP value (524).
		if (flags & BPF_F_NO_PREALLOC)
			return -524;
		if (flags & BPF_F_NO_COMMON_LRU)
			return -ENOTSUP;
		if (key_size == 0 || value_size == 0 || max_entries == 0 ||
		    (flags & BPF_F_NUMA_NODE))
			return -EINVAL;
		const uint64_t stride = (uint64_t(value_size) + 7) & ~7ULL;
		const uint64_t page = getpagesize();
		const uint64_t percpu_limit = ((32768 + page - 1) / page) * page;
		const uint64_t all_cpus = stride * std::max(1, bpftime_possible_cpus());
		if (stride > percpu_limit || all_cpus > UINT32_MAX ||
		    max_entries > (1ULL << 31))
			return -E2BIG;
		const uint64_t entry = 8 + ((uint64_t(key_size) + 7) & ~7ULL) + all_cpus;
		const uint64_t overhead = bpftime_hasher::next_pow2(max_entries) * 8ULL +
			(uint64_t(max_entries) + 1) * 8;
		if (overhead > SIZE_MAX || entry > (SIZE_MAX - overhead) / max_entries)
			return -E2BIG;
		return make_impl.template operator()<lru_hash_map_impl>(
			memory, per_cpu_hash_tag{}, key_size, value_size,
			max_entries, runtime_ncpu, runtime_slots);
	}
	case bpf_map_type::BPF_MAP_TYPE_QUEUE:
	case bpf_map_type::BPF_MAP_TYPE_STACK: {
		// Mirrors the kernel's queue_stack_map_alloc_check(): queue
		// and stack maps are keyless and accept only the NUMA-node and
		// access flags, so a nonzero key size, an empty value or map,
		// BPF_F_NO_PREALLOC and every other creation flag fail with
		// EINVAL before shared memory is touched.
		const uint64_t allowed = BPF_F_NUMA_NODE | BPF_F_RDONLY |
			BPF_F_WRONLY | BPF_F_RDONLY_PROG |
			BPF_F_WRONLY_PROG;
		if (key_size != 0 || value_size == 0 || max_entries == 0 ||
		    (flags & ~allowed) ||
		    (flags & (BPF_F_RDONLY | BPF_F_WRONLY)) ==
			(BPF_F_RDONLY | BPF_F_WRONLY) ||
		    (flags & (BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG)) ==
			(BPF_F_RDONLY_PROG | BPF_F_WRONLY_PROG))
			return -EINVAL;
		return make_impl.template operator()<queue_stack_map_data>(
			memory, value_size, max_entries);
	}
	case bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER: {
		// nr_hashes is the low nibble of map_extra (0 defaults to 5);
		// stray high bits and zero-sized maps are kernel-invalid.
		if (key_size != 0 || value_size == 0 || max_entries == 0 ||
		    (attr.map_extra & ~0xFULL) != 0)
			return -EINVAL;
		unsigned int nr_hashes =
			static_cast<unsigned int>(attr.map_extra & 0xF);
		if (nr_hashes == 0)
			nr_hashes = 5;
		return make_impl.template operator()<bloom_filter_map_data>(
			memory, value_size, max_entries, nr_hashes,
			BloomHashAlgorithm::JHASH);
	}
	case bpf_map_type::BPF_MAP_TYPE_STACK_TRACE:
		if (key_size != sizeof(uint32_t) ||
		    value_size % sizeof(uint64_t) != 0 || max_entries == 0)
			return -EINVAL;
		return make_impl.template operator()<stack_trace_map_data>(
			memory, key_size, value_size, max_entries);
	case bpf_map_type::BPF_MAP_TYPE_ARRAY_OF_MAPS:
		// inner fd is stored as a uint32; reject mismatched value_size so
		// the syscall memcpy path can never over-read/truncate (M13 follow-up).
		if (value_size != sizeof(uint32_t))
			return -EINVAL;
		return make_impl.template operator()<array_map_impl>(
			array_map_kind::MAP_OF_MAPS, memory, max_entries);
	case bpf_map_type::BPF_MAP_TYPE_HASH_OF_MAPS:
		if (value_size != sizeof(uint32_t))
			return -EINVAL;
		return make_impl.template operator()<hash_map_of_maps_impl>(
			memory, key_size, max_entries,
			static_cast<uint32_t>(flags));
	case bpf_map_type::BPF_MAP_TYPE_LRU_HASH:
		return make_impl.template operator()<lru_hash_map_impl>(
			memory, max_entries, key_size, value_size);
	case bpf_map_type::BPF_MAP_TYPE_LPM_TRIE:
		// The Rust geometry routine is the single source of creation
		// limits: a zero required size means invalid parameters.
		if (bpftime_runtime_rs_lpm_required_bytes(
			    key_size, value_size, max_entries) == 0)
			return -EINVAL;
		return make_impl.template operator()<lpm_trie_storage>(
			shm_init_ctx(memory), key_size, value_size, max_entries);
	case bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_HASH:
	case bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY:
	case bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY:
		// Built in the Linux-only attach library through a weak entry
		// point; the fallback rejects the type when it is not linked.
		{
			int rc = 0;
			void *raw = bpftime_kernel_user_map_alloc(
				id, name, attr, memory, &rc);
			if (raw == nullptr)
				return rc;
			map_impl_ptr = raw;
			init_refcnt();
			return 0;
		}
default: {
	// GPU maps cross to their attach-backend implementation through the
	// direct weak hook, independent of the third-party external-map opt-in.
	if (is_gpu_map_type(type)) {
		map_impl_ptr = nullptr;
		return bpftime_gpu_map_alloc(id, name, &attr);
	}
	const bool allow_external =
		bpftime_get_runtime_config().allow_non_buildin_map_types;
	if (auto func_ptr = global_map_ops_table[(int)type].alloc_map;
	    func_ptr && allow_external) {
		SPDLOG_INFO("registered map type: {}", (int)type);
		map_impl_ptr = nullptr;
		return func_ptr(id, name, attr);
	}
	if (allow_external) {
		SPDLOG_INFO("non-builtin map type: {}", (int)type);
		map_impl_ptr = nullptr;
		return 0;
	}
	SPDLOG_ERROR("[map_init] Unsupported map type: {}", (int)type);
	return -EOPNOTSUPP;
}
	}
}

std::shared_ptr<array_map_impl>
bpf_map_handler::retain_array_map(managed_shared_memory &memory) const
{
	auto array = try_get_array_map_impl();
	return retain_impl(memory, array.value_or(nullptr));
}

std::shared_ptr<basic_hash_map_impl<false>>
bpf_map_handler::retain_hash_map(managed_shared_memory &memory) const
{
	if (type != bpf_map_type::BPF_MAP_TYPE_HASH)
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
	if (map_impl_ptr.get() == nullptr) {
		return;
	}
	void *impl = map_impl_ptr.get();

	if (map_refcnt_ptr.get() != nullptr) {
		auto prev = map_refcnt_ptr->fetch_sub(1,
						      std::memory_order_acq_rel);
		if (prev > 1) {
			map_impl_ptr = nullptr;
			map_refcnt_ptr = nullptr;
			return;
		}
		memory.destroy_ptr(map_refcnt_ptr.get());
		map_refcnt_ptr = nullptr;
	}

	// Ring buffers and tries bypass generic element dispatch.
	auto run_default_free = [&]() {
		if (type == bpf_map_type::BPF_MAP_TYPE_RINGBUF)
			return memory.destroy_ptr(
				static_cast<ringbuf_map_impl *>(impl));
		if (type == bpf_map_type::BPF_MAP_TYPE_LPM_TRIE)
			return memory.destroy_ptr(
				static_cast<lpm_trie_storage *>(impl));
		if (is_kernel_user_map_type(type)) {
			bpftime_kernel_user_map_free((int)type, impl, memory);
			return;
		}
		if (is_gpu_map_type(type)) {
			bpftime_gpu_map_free(id);
			return;
		}
		auto func_ptr = global_map_ops_table[(int)type].map_free;
		if (func_ptr)
			func_ptr(id);
		else
			SPDLOG_ERROR("[map_free] Unsupported map type: {}",
				     (int)type);
	};
	visit_map_impl(
		type, impl,
		[&](auto *map_impl) { memory.destroy_ptr(map_impl); },
		run_default_free);
	map_impl_ptr = nullptr;
	map_refcnt_ptr = nullptr;
}

int bpftime_register_map_ops(int map_type, bpftime_map_ops *ops)
{
	if (map_type < 0 || map_type >= (int)bpf_map_type::BPF_MAP_TYPE_MAX) {
		SPDLOG_ERROR("Invalid map type: {}", map_type);
		return -1;
	}
	global_map_ops_table[map_type] = *ops;
	return 0;
}

void bpf_map_handler::install_external_map_impl(
	void *raw, boost::interprocess::managed_shared_memory &memory) const
{
	map_impl_ptr = raw;
	if (map_refcnt_ptr.get() == nullptr) {
		map_refcnt_ptr = shm_construct<map_refcount_t>(
			memory, boost::interprocess::anonymous_instance, 1);
	} else {
		map_refcnt_ptr->store(1, std::memory_order_relaxed);
	}
}

long bpf_map_handler::map_push_elem(const void *value, uint64_t flags,
				    bool from_syscall) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall, BPF_F_RDONLY))
		return -EPERM;
	if (type == bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER) {
		auto h = bloom_abi(static_cast<bloom_filter_map_data *>(
			map_impl_ptr.get()));
		return bpftime_rs_bloom_push(&h, value, flags);
	}
	if (type != bpf_map_type::BPF_MAP_TYPE_QUEUE &&
	    type != bpf_map_type::BPF_MAP_TYPE_STACK)
		return unsupported_map_op(type, "map_push_elem");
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
	if (syscall_denied_by_flags(this->flags, from_syscall,
				    BPF_F_RDONLY | BPF_F_WRONLY))
		return -EPERM;
	if (type != bpf_map_type::BPF_MAP_TYPE_QUEUE &&
	    type != bpf_map_type::BPF_MAP_TYPE_STACK)
		return unsupported_map_op(type, "map_pop_elem");
	if (!value)
		return -EINVAL;
	auto *impl = static_cast<queue_stack_map_data *>(map_impl_ptr.get());
	return with_robust_shm_lock(
		true, from_syscall, impl->lock,
		[&]() -> long {
			auto h = queue_stack_abi(impl, type);
			return bpftime_rs_queue_stack_read(&h, value, 1);
		},
		"queue_stack_map");
}

long bpf_map_handler::map_lookup_and_delete_elem(const void *key, void *value,
						 bool from_syscall) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall,
				    BPF_F_RDONLY | BPF_F_WRONLY))
		return -EPERM;
	auto unsupported = [&] {
		return unsupported_map_op(type, "map_lookup_and_delete_elem");
	};
	return visit_map_impl(
		type, map_impl_ptr.get(),
		[&]<typename T>(T *impl) -> long {
			if constexpr (is_hash_family_v<T>) {
				if (is_percpu_map_type(type))
					return impl->lookup_and_delete_userspace(
						key, value, from_syscall);
				return impl->lookup_and_delete(key, value,
							       from_syscall);
			} else if constexpr (std::is_same_v<
						     T, stack_trace_map_data>) {
				if (!key)
					return -EINVAL;
				auto h = stack_trace_abi(impl);
				return bpftime_rs_stacktrace_remove(
					&h, *static_cast<const uint32_t *>(key),
					static_cast<uint64_t *>(value));
			} else if constexpr (std::is_same_v<
						     T, queue_stack_map_data>) {
				return map_pop_elem(value, from_syscall);
			}
			return unsupported();
		},
		unsupported);
}

long bpf_map_handler::map_peek_elem(void *value, bool from_syscall) const
{
	if (syscall_denied_by_flags(this->flags, from_syscall, BPF_F_WRONLY))
		return -EPERM;
	if (type == bpf_map_type::BPF_MAP_TYPE_BLOOM_FILTER) {
		auto h = bloom_abi(static_cast<bloom_filter_map_data *>(
			map_impl_ptr.get()));
		return bpftime_rs_bloom_peek(&h, value);
	}
	if (type != bpf_map_type::BPF_MAP_TYPE_QUEUE &&
	    type != bpf_map_type::BPF_MAP_TYPE_STACK)
		return unsupported_map_op(type, "map_peek_elem");
	if (!value)
		return -EINVAL;
	auto *impl = static_cast<queue_stack_map_data *>(map_impl_ptr.get());
	return with_robust_shm_lock(
		true, from_syscall, impl->lock,
		[&]() -> long {
			auto h = queue_stack_abi(impl, type);
			return bpftime_rs_queue_stack_read(&h, value, 0);
		},
		"queue_stack_map");
}
} // namespace bpftime

#undef BPFTIME_ALWAYS_INLINE
