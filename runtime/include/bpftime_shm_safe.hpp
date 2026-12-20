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
#include "shm_segment.hpp"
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

template <class T> constexpr bool shm_safe();

struct shm_any_field {
	template <typename U> operator U() const noexcept;
};

struct shm_safe_field {
	template <typename U>
	requires(shm_safe<U>()) operator U() const noexcept;
};

template <class T, class Field, std::size_t... I>
constexpr bool can_brace(std::index_sequence<I...>) noexcept
{
	return requires
	{
		T{ (static_cast<void>(I), Field{})... };
	};
}

// Inspects small plain aggregates (up to 8 flattened fields) and rejects any
// aggregate holding C++ reference members (!is_default_constructible_v).
// Non-aggregate classes with private members cannot be reflected in C++20;
// they are covered by the top-level polymorphism/pointer/STL checks and the
// non-copyable shm_init_ctx constructor discipline.
template <class T, std::size_t N = 9>
constexpr bool aggregate_shm_safe() noexcept
{
	if constexpr (!std::is_aggregate_v<T> || std::is_union_v<T> ||
		      !std::is_copy_constructible_v<T>)
		return true;
	else if constexpr (!std::is_default_constructible_v<T>)
		return false;
	else if constexpr (N == 0)
		return true;
	else if constexpr (can_brace<T, shm_any_field>(
				   std::make_index_sequence<N>{}))
		return N == 9 || can_brace<T, shm_safe_field>(
					 std::make_index_sequence<N>{});
	else
		return aggregate_shm_safe<T, N - 1>();
}

template <class T> constexpr bool shm_fields_safe = aggregate_shm_safe<T>();
template <class T>
constexpr bool shm_fields_safe<std::optional<T>> = shm_safe<T>();
template <class A, class B>
constexpr bool
	shm_fields_safe<std::pair<A, B>> = shm_safe<A>() && shm_safe<B>();
template <class... T>
constexpr bool shm_fields_safe<std::tuple<T...>> = (shm_safe<T>() && ...);
template <class... T>
constexpr bool shm_fields_safe<std::variant<T...>> = (shm_safe<T>() && ...);

template <class T> constexpr bool shm_safe()
{
	using U = std::remove_cv_t<std::remove_all_extents_t<T>>;
	return !std::is_pointer_v<U> && !std::is_member_pointer_v<U> &&
	       !std::is_reference_v<U> && !std::is_polymorphic_v<U> &&
	       !std::is_same_v<U, shm_init_ctx> && !shm_unsafe<U> &&
	       shm_fields_safe<U>;
}

} // namespace detail

// Compile-time gate for types placed inside managed_shared_memory:
// rejects virtual tables (vptr), raw/member pointers, references, shm_init_ctx,
// and process-local STL heap containers or std::mutex instances.
template <typename T>
concept shm_safe_type = detail::shm_safe<T>();

template <shm_safe_type T, class... Args>
T *shm_construct(managed_shared_memory &memory, const char *name,
		 Args &&...args)
{
	return memory.construct<T>(name)(std::forward<Args>(args)...);
}

template <shm_safe_type T, class... Args>
T *shm_find_or_construct(managed_shared_memory &memory, const char *name,
			 Args &&...args)
{
	return memory.find_or_construct<T>(name)(std::forward<Args>(args)...);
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
			ptr = m->make<T>(n, anonymous_instance,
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

} // namespace bpftime

#endif // _BPFTIME_SHM_SAFE_HPP
