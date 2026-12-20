// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_runtime_rs.h>
#include <pthread.h>
#include <type_traits>

namespace bpftime
{
static_assert(sizeof(bpftime_shm_lock_t) >= sizeof(pthread_mutex_t));
static_assert(sizeof(bpftime_shm_lock_t::mutex) == sizeof(pthread_mutex_t));
static_assert(alignof(bpftime_shm_lock_t) == alignof(pthread_mutex_t));
static_assert(sizeof(pthread_mutexattr_t) <= 16 &&
	      alignof(pthread_mutexattr_t) <= 8);

struct robust_shm_mutex : bpftime_shm_lock_t {
	robust_shm_mutex() noexcept : bpftime_shm_lock_t{}
	{
		bpftime_shm_lock_init(this);
	}
	~robust_shm_mutex()
	{
		bpftime_shm_lock_destroy(this);
	}
	robust_shm_mutex(const robust_shm_mutex &) = delete;
	robust_shm_mutex &operator=(const robust_shm_mutex &) = delete;
	bool lock(const char * = nullptr) noexcept
	{
		return bpftime_shm_lock_acquire(this, true) == 0;
	}
	bool try_lock() noexcept
	{
		return bpftime_shm_lock_try_acquire(this);
	}
	void unlock() noexcept
	{
		bpftime_shm_lock_release(this);
	}
};
static_assert(sizeof(robust_shm_mutex) == sizeof(bpftime_shm_lock_t));
using robust_shm_recovering_mutex = robust_shm_mutex;

inline constexpr auto get_shm_trylock_skip_count =
	bpftime_shm_lock_trylock_skips;

class shm_guard {
	robust_shm_mutex *const held;

    public:
	shm_guard(robust_shm_mutex &m, bool acquired) noexcept
		: held(acquired ? &m : nullptr)
	{
	}
	shm_guard(const shm_guard &) = delete;
	shm_guard &operator=(const shm_guard &) = delete;
	~shm_guard() noexcept
	{
		if (held)
			held->unlock();
	}
	bool owns_lock() const noexcept
	{
		return held != nullptr;
	}
};

struct robust_shm_lock_guard : shm_guard {
	explicit robust_shm_lock_guard(robust_shm_mutex &m,
				       const char * = nullptr) noexcept
		: shm_guard(m, m.lock())
	{
	}
};
struct robust_shm_trylock_guard : shm_guard {
	explicit robust_shm_trylock_guard(robust_shm_mutex &m,
					  unsigned n = 1) noexcept
		: shm_guard(m, bpftime_shm_lock_try_acquire_bounded(&m, n))
	{
	}
};

template <typename Fn>
inline decltype(auto) with_robust_shm_lock(bool should_lock, bool blocking,
					   robust_shm_mutex &m, Fn &&fn,
					   const char * = nullptr)
{
	if (!should_lock)
		return fn();
	int rc = bpftime_shm_lock_acquire(&m, blocking);
	shm_guard g(m, rc == 0);
	if (g.owns_lock())
		return fn();
	using Ret = std::invoke_result_t<Fn>;
	if constexpr (std::is_pointer_v<Ret>)
		return Ret(nullptr);
	else
		return Ret(rc);
}
} // namespace bpftime
