/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_SHM_SAFE_HPP
#define _BPFTIME_SHM_SAFE_HPP

#include "bpftime_config.hpp"
#include <array>
#include <atomic>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace bpftime
{

using boost::interprocess::managed_shared_memory;
class shm_init_ctx;

namespace detail
{

// Reject process-local owners regardless of their allocator or deleter.
template <class T> constexpr bool shm_unsafe = false;
template <class... T> constexpr bool shm_unsafe<std::basic_string<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::vector<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::map<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::multimap<T...>> = true;
template <class... T>
constexpr bool shm_unsafe<std::unordered_map<T...>> = true;
template <class... T>
constexpr bool shm_unsafe<std::unordered_multimap<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::set<T...>> = true;
template <class... T>
constexpr bool shm_unsafe<std::unordered_set<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::function<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::unique_ptr<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::shared_ptr<T...>> = true;
template <class... T> constexpr bool shm_unsafe<std::weak_ptr<T...>> = true;
template <> inline constexpr bool shm_unsafe<std::mutex> = true;
template <> inline constexpr bool shm_unsafe<std::recursive_mutex> = true;

template <typename T> struct is_shm_safe_impl;

struct shm_any_field {
	template <typename U> operator U() const noexcept;
};

struct shm_safe_field {
	template <typename U>
	requires(is_shm_safe_impl<U>::value)
	operator U() const noexcept;
};

template <typename T, std::size_t... I>
constexpr bool can_brace_any(std::index_sequence<I...>) noexcept
{
	return requires { T{ (static_cast<void>(I), shm_any_field{})... }; };
}

template <typename T, std::size_t... I>
constexpr bool can_brace_safe(std::index_sequence<I...>) noexcept
{
	return requires { T{ (static_cast<void>(I), shm_safe_field{})... }; };
}

template <typename T, std::size_t N = 8>
constexpr bool small_aggregate_shm_safe() noexcept
{
	if constexpr (N == 0) {
		return true;
	} else if constexpr (can_brace_any<T>(std::make_index_sequence<N>{})) {
		return can_brace_safe<T>(std::make_index_sequence<N>{});
	} else {
		return small_aggregate_shm_safe<T, N - 1>();
	}
}

// Inspects small plain aggregates (up to 8 flattened fields) and rejects any
// aggregate holding C++ reference members (!is_default_constructible_v).
// Non-aggregate classes with private members cannot be reflected in C++20;
// they are covered by the top-level polymorphism/pointer/STL checks and the
// non-copyable shm_init_ctx constructor discipline.
template <typename T> constexpr bool aggregate_shm_safe() noexcept
{
	if constexpr (!std::is_aggregate_v<T> || std::is_union_v<T> ||
		      !std::is_copy_constructible_v<T>) {
		return true;
	} else if constexpr (!std::is_default_constructible_v<T>) {
		return false;
	} else if constexpr (can_brace_any<T>(std::make_index_sequence<9>{})) {
		return true;
	} else {
		return small_aggregate_shm_safe<T>();
	}
}

template <typename T> struct is_shm_safe_compound : std::true_type {};

template <typename E>
struct is_shm_safe_compound<std::optional<E>> : is_shm_safe_impl<E> {};

template <typename A, typename B>
struct is_shm_safe_compound<std::pair<A, B>>
	: std::bool_constant<is_shm_safe_impl<A>::value &&
			     is_shm_safe_impl<B>::value> {};

template <typename... Es>
struct is_shm_safe_compound<std::tuple<Es...>>
	: std::bool_constant<(is_shm_safe_impl<Es>::value && ...)> {};

template <typename... Es>
struct is_shm_safe_compound<std::variant<Es...>>
	: std::bool_constant<(is_shm_safe_impl<Es>::value && ...)> {};

template <typename T> struct is_shm_safe_unqualified {
	static constexpr bool value =
		!std::is_pointer_v<T> && !std::is_member_pointer_v<T> &&
		!std::is_reference_v<T> && !std::is_polymorphic_v<T> &&
		!std::is_same_v<T, shm_init_ctx> && !shm_unsafe<T> &&
		is_shm_safe_compound<T>::value && aggregate_shm_safe<T>();
};

template <typename E, std::size_t N> struct is_shm_safe_unqualified<E[N]> {
	static constexpr bool value = is_shm_safe_impl<E>::value;
};

template <typename T> struct is_shm_safe_impl {
	static constexpr bool value =
		!std::is_pointer_v<T> && !std::is_reference_v<T> &&
		is_shm_safe_unqualified<std::remove_cv_t<T>>::value;
};

} // namespace detail

// Compile-time gate for types placed inside managed_shared_memory:
// rejects virtual tables (vptr), raw/member pointers, references, shm_init_ctx,
// and process-local STL heap containers or std::mutex instances.
template <typename T>
concept shm_safe_type = detail::is_shm_safe_impl<T>::value;

template <shm_safe_type T, typename Memory, typename NameOrTag,
	  typename... Args>
T *shm_construct(Memory &memory, const NameOrTag &name_or_tag, Args &&...args)
{
	return memory.template construct<T>(name_or_tag)(
		std::forward<Args>(args)...);
}

template <shm_safe_type T, typename Memory, typename... Args>
T *shm_find_or_construct(Memory &memory, const char *name, Args &&...args)
{
	return memory.template find_or_construct<T>(name)(
		std::forward<Args>(args)...);
}

// Non-copyable, non-storable construction context passed to SHM object
// constructors instead of a process-local managed_shared_memory& (#959).
class shm_init_ctx {
    public:
	using segment_manager_t = managed_shared_memory::segment_manager;

	shm_init_ctx(managed_shared_memory &mem) noexcept
		: sm_(mem.get_segment_manager())
	{
	}

	shm_init_ctx(const shm_init_ctx &) = delete;
	shm_init_ctx &operator=(const shm_init_ctx &) = delete;

	segment_manager_t *segment_manager() const noexcept
	{
		return sm_;
	}

    private:
	segment_manager_t *sm_;
};

// Both addresses slide together on remap. Copying to a different slot
// rebases the displacement. One byte into the pointer itself denotes null.
template <class T> class shm_offset_ptr {
	intptr_t offset;

    public:
	shm_offset_ptr(T *p = nullptr) noexcept
		: offset(p ? uintptr_t(p) - uintptr_t(this) : 1)
	{
	}
	shm_offset_ptr(const shm_offset_ptr &p) noexcept
		: shm_offset_ptr(p.get())
	{
	}
	shm_offset_ptr &operator=(const shm_offset_ptr &p) noexcept
	{
		offset = p ? uintptr_t(p.get()) - uintptr_t(this) : 1;
		return *this;
	}
	T *get() const noexcept
	{
		uintptr_t address = uintptr_t(this) + offset;
		return reinterpret_cast<T *>(address & -uintptr_t(offset != 1));
	}
	T *operator->() const noexcept
	{
		return get();
	}
	explicit operator bool() const noexcept
	{
		return offset != 1;
	}
};

// A single anonymous array, including its owner, relocates with the segment.
// Setup and AOT loading replace whole buffers. No capacity or growth policy.
template <shm_safe_type T> class shm_array {
	using manager = managed_shared_memory::segment_manager;
	shm_offset_ptr<manager> owner;
	shm_offset_ptr<T> ptr;
	size_t count = 0;

    public:
	explicit shm_array(manager *m) : owner(m)
	{
	}
	template <class... Args>
	shm_array(size_t n, manager *m, Args &&...args) : owner(m), count(n)
	{
		if (n)
			ptr = m->construct<T>(
				boost::interprocess::anonymous_instance)[n](
				std::forward<Args>(args)...);
	}
	shm_array(shm_array &&a) noexcept
		: owner(a.owner), ptr(std::exchange(a.ptr, nullptr)),
		  count(std::exchange(a.count, 0))
	{
	}
	shm_array &operator=(shm_array &&a) noexcept
	{
		std::swap(owner, a.owner);
		std::swap(ptr, a.ptr);
		std::swap(count, a.count);
		return *this;
	}
	~shm_array()
	{
		if (ptr)
			owner->destroy_ptr(ptr.get());
	}
	void resize(size_t n)
	{
		if (n != count)
			*this = shm_array(n, owner.get());
	}
	T *get() const
	{
		return ptr.get();
	}
	T *data() const
	{
		return ptr.get();
	}
	size_t size() const
	{
		return count;
	}
	T &operator[](size_t i) const
	{
		return data()[i];
	}
	T *begin() const
	{
		return data();
	}
	T *end() const
	{
		return data() + count;
	}
};

// Index of a shared-memory handler/map slot (bpf_map_handler::id). It is the
// direct, process-independent key for per-process OS handle tables: the same
// map occupies the same handler slot in every process that maps the segment.
using shm_map_slot = uint32_t;

// Process-local, trivially destructible .bss slot table holding the OS handles
// (map_fd, pfd, transporter_prog_fd, mmap_ptr) that must not live in shared
// memory. The array is indexed directly by the handler slot, so every
// operation is one O(1) indexed access: no hashing, no open addressing, no
// linear probe, no duplicate scan, no lock, no heap allocation, no exception,
// and no host errno write.
//
// Each ready slot records the identity (the map's kernel_map_id) of the map
// that populated it. Handler slots are recycled after a map is destroyed, and
// eviction only runs in the destroying process, so another process may still
// hold a ready slot for a recycled index. A ready hit whose identity differs
// from the expected map therefore fails open with -ESTALE instead of silently
// using the previous occupant's fd or mmap. BUSY only exists while one thread
// runs the initializer; a process forked in that window inherits BUSY and
// fails open with -EBUSY instead of blocking.
template <typename Payload, std::size_t Capacity = DEFAULT_MAX_FD_COUNT>
class process_local_slot_table {
	static_assert(std::is_trivially_destructible_v<Payload>);

	struct slot {
		std::atomic<uint32_t> state{ kEmpty };
		uint32_t ident = 0;
		Payload payload{};
	};
	std::array<slot, Capacity> slots_{};

	static constexpr uint32_t kEmpty = 0;
	static constexpr uint32_t kBusy = 1;
	static constexpr uint32_t kReady = 2;

    public:
	constexpr process_local_slot_table() noexcept = default;

	// Returns the cached payload for a ready slot whose identity matches
	// expected_ident; a recycled (stale) or not-yet-ready slot yields
	// nullptr so the caller fails open.
	Payload *find(shm_map_slot idx, uint32_t expected_ident) noexcept
	{
		if (idx >= Capacity) [[unlikely]]
			return nullptr;
		slot &s = slots_[idx];
		if (s.state.load(std::memory_order_acquire) != kReady ||
		    s.ident != expected_ident)
			return nullptr;
		return &s.payload;
	}

	template <typename InitFn>
	Payload *get_or_init(shm_map_slot idx, uint32_t expected_ident,
			     InitFn &&init_fn, int *err_out = nullptr) noexcept
	{
		static_assert(std::is_nothrow_invocable_r_v<int, InitFn,
							     Payload &>);
		auto fail = [err_out](int rc) noexcept -> Payload * {
			if (err_out)
				*err_out = rc;
			return nullptr;
		};
		if (idx >= Capacity) [[unlikely]]
			return fail(-ENOSPC);
		slot &s = slots_[idx];
		const uint32_t state =
			s.state.load(std::memory_order_acquire);
		if (state == kReady) [[likely]]
			return s.ident == expected_ident ? &s.payload :
							   fail(-ESTALE);
		if (state == kBusy) [[unlikely]]
			return fail(-EBUSY);
		uint32_t expected = kEmpty;
		if (!s.state.compare_exchange_strong(
			    expected, kBusy, std::memory_order_acq_rel,
			    std::memory_order_acquire)) {
			if (expected == kReady)
				return s.ident == expected_ident ?
					       &s.payload :
					       fail(-ESTALE);
			return fail(-EBUSY);
		}
		Payload tmp{};
		if (const int rc = init_fn(tmp); rc != 0) {
			s.state.store(kEmpty, std::memory_order_release);
			return fail(rc < 0 ? rc : -ENOMEM);
		}
		s.payload = tmp;
		s.ident = expected_ident;
		s.state.store(kReady, std::memory_order_release);
		return &s.payload;
	}

	template <typename CleanupFn>
	void evict(shm_map_slot idx, CleanupFn &&cleanup_fn) noexcept
	{
		static_assert(std::is_nothrow_invocable_v<CleanupFn,
							   Payload &>);
		if (idx >= Capacity)
			return;
		slot &s = slots_[idx];
		if (s.state.exchange(kEmpty, std::memory_order_acq_rel) ==
		    kReady)
			cleanup_fn(s.payload);
		s.ident = 0;
		s.payload = Payload{};
	}
};

} // namespace bpftime

#endif // _BPFTIME_SHM_SAFE_HPP
