/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#ifndef ROBUST_SHM_MUTEX_HPP
#define ROBUST_SHM_MUTEX_HPP

#include "spdlog/spdlog.h"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <pthread.h>
#include <sched.h>
#include <type_traits>

namespace bpftime
{

// Process-shared pthread mutex for cross-process SHM synchronization (ROBUST on
// Linux): lock()/try_lock() latch ENOTRECOVERABLE on EOWNERDEAD; lock_and_recover()
// marks pure mutual-exclusion slots consistent.
class robust_shm_mutex {
	pthread_mutex_t mutex = PTHREAD_MUTEX_INITIALIZER;
	std::atomic<uint32_t> unrecoverable{ 0 };
	const bool recover_dead_owner;

	void latch_dead_owner() noexcept
	{
		unrecoverable.store(1, std::memory_order_release);
#ifdef __linux__
		(void)pthread_mutex_consistent(&mutex);
#endif
		pthread_mutex_unlock(&mutex);
	}

    public:
	// unrecoverable states: 0 = healthy, 1 = dead owner latched, 2 = init failed
	robust_shm_mutex(bool recover = false) noexcept
		: recover_dead_owner(recover)
	{
		pthread_mutexattr_t attr;
		int rc = pthread_mutexattr_init(&attr);
		if (rc == 0) {
			rc = pthread_mutexattr_setpshared(
				&attr, PTHREAD_PROCESS_SHARED);
#ifdef __linux__
			if (rc == 0)
				rc = pthread_mutexattr_setrobust(
					&attr, PTHREAD_MUTEX_ROBUST);
#endif
			if (rc == 0)
				rc = pthread_mutex_init(&mutex, &attr);
			pthread_mutexattr_destroy(&attr);
		}
		if (rc != 0) {
			unrecoverable.store(2, std::memory_order_release);
			SPDLOG_ERROR("robust_shm_mutex init failed: rc={}", rc);
		}
	}
	~robust_shm_mutex() { pthread_mutex_destroy(&mutex); }
	robust_shm_mutex(const robust_shm_mutex &) = delete;
	robust_shm_mutex &operator=(const robust_shm_mutex &) = delete;

	bool lock([[maybe_unused]] const char *label = nullptr)
	{
		if (unrecoverable.load(std::memory_order_acquire))
			return errno = EBUSY, false;
		int rc = pthread_mutex_lock(&mutex);
#ifdef __linux__
		if (rc == EOWNERDEAD) {
			if (recover_dead_owner &&
			    pthread_mutex_consistent(&mutex) == 0)
				return true;
			latch_dead_owner();
			SPDLOG_ERROR(
				"SHM robust mutex (guard '{}') owner died (EOWNERDEAD); latching unrecoverable, future lockers fail with EBUSY",
				label ? label : "unlabeled");
			return errno = EBUSY, false;
		}
		if (rc == ENOTRECOVERABLE)
			return errno = EBUSY, false;
#endif
		if (rc != 0)
			return errno = rc, false;
		if (unrecoverable.load(std::memory_order_acquire))
			return pthread_mutex_unlock(&mutex), errno = EBUSY, false;
		return true;
	}

	bool lock_and_recover()
	{
		if (unrecoverable.load(std::memory_order_acquire) == 2)
			return errno = EBUSY, false;
		int rc = pthread_mutex_lock(&mutex);
#ifdef __linux__
		if (rc == EOWNERDEAD) {
			rc = pthread_mutex_consistent(&mutex);
			if (rc != 0) {
				pthread_mutex_unlock(&mutex);
				errno = rc;
				return false;
			}
			return true;
		}
#endif
		if (rc != 0) {
			errno = rc;
			return false;
		}
		return true;
	}

	bool try_lock() noexcept
	{
		if (unrecoverable.load(std::memory_order_acquire))
			return false;
		const int saved = errno, rc = pthread_mutex_trylock(&mutex);
#ifdef __linux__
		if (rc == EOWNERDEAD) {
			if (recover_dead_owner &&
			    pthread_mutex_consistent(&mutex) == 0)
				return errno = saved, true;
			latch_dead_owner();
		}
#endif
		bool ok = (rc == 0);
		if (ok && unrecoverable.load(std::memory_order_acquire)) {
			pthread_mutex_unlock(&mutex);
			ok = false;
		}
		errno = saved;
		return ok;
	}

	bool is_unrecoverable() const noexcept
	{
		return unrecoverable.load(std::memory_order_acquire) != 0;
	}

	void unlock() { pthread_mutex_unlock(&mutex); }
};

// L1 for structures a dead owner cannot leave inconsistent: lock()/try_lock()
// mark the mutex consistent on EOWNERDEAD and continue instead of latching.
struct robust_shm_recovering_mutex : robust_shm_mutex {
	robust_shm_recovering_mutex() : robust_shm_mutex(true) {}
};

inline std::atomic<uint64_t> shm_trylock_skips{ 0 };
inline uint64_t get_shm_trylock_skip_count() noexcept
{
	return shm_trylock_skips.load(std::memory_order_relaxed);
}

inline int try_lease_shm_slot(robust_shm_recovering_mutex *slots, int count,
			      int preferred) noexcept
{
	if (!slots || count <= 0)
		return -1;
	const int start = preferred >= 0 ? (preferred % count) : 0;
	for (int i = 0; i < count; ++i) {
		const int idx = (start + i) % count;
		if (slots[idx].try_lock())
			return idx;
	}
	shm_trylock_skips.fetch_add(1, std::memory_order_relaxed);
	return -1;
}

inline void release_shm_slot(robust_shm_recovering_mutex *slots, int count,
			     int slot) noexcept
{
	if (slots && slot >= 0 && slot < count)
		slots[slot].unlock();
}

class robust_shm_lock_guard {
	robust_shm_mutex *mutex;

    public:
	explicit robust_shm_lock_guard(robust_shm_mutex &m,
				       const char *label = nullptr)
		: mutex(m.lock(label) ? &m : nullptr)
	{
	}
	~robust_shm_lock_guard()
	{
		if (mutex)
			mutex->unlock();
	}
	bool owns_lock() const { return mutex != nullptr; }
	robust_shm_lock_guard(const robust_shm_lock_guard &) = delete;
	robust_shm_lock_guard &operator=(const robust_shm_lock_guard &) = delete;
};

class robust_shm_trylock_guard {
	robust_shm_mutex *mutex;

	static inline void cpu_relax() noexcept
	{
#if defined(__x86_64__) || defined(__i386__)
		asm volatile("pause" ::: "memory");
#elif defined(__aarch64__)
		asm volatile("yield" ::: "memory");
#elif defined(__riscv)
		asm volatile("nop" ::: "memory");
#endif
	}

    public:
	explicit robust_shm_trylock_guard(robust_shm_mutex &m,
					  unsigned max_attempts = 1) noexcept
		: mutex(nullptr)
	{
		const unsigned limit = max_attempts == 0 ? 1 : max_attempts;
		for (unsigned i = 0; i < limit; ++i) {
			if (m.try_lock()) {
				mutex = &m;
				return;
			}
			if (m.is_unrecoverable())
				break;
			if (i + 1 < limit)
				cpu_relax();
		}
		shm_trylock_skips.fetch_add(1, std::memory_order_relaxed);
	}
	~robust_shm_trylock_guard()
	{
		if (mutex)
			mutex->unlock();
	}
	bool owns_lock() const noexcept { return mutex != nullptr; }
	robust_shm_trylock_guard(const robust_shm_trylock_guard &) = delete;
	robust_shm_trylock_guard &
	operator=(const robust_shm_trylock_guard &) = delete;
};

// Bounded non-blocking trylock retries absorb brief peer critical sections on
// contended SHM locks with zero syscalls while capping worst-case SIGSTOP spin
// under 1 us (~0.46 us on x86_64) and taking 0 retries on EOWNERDEAD/SIGKILL.
inline constexpr unsigned kNonBlockingTryLockAttempts = 16;

template <typename Fn>
inline decltype(auto)
with_robust_shm_lock(bool should_lock, bool blocking, robust_shm_mutex &lock,
		     Fn &&fn, const char *label = "bpf_map_handler")
{
	using Ret = std::invoke_result_t<Fn>;
	if (!should_lock)
		return fn();
	if (blocking) {
		robust_shm_lock_guard g(lock, label);
		if (!g.owns_lock()) {
			if constexpr (std::is_pointer_v<Ret>)
				return Ret(nullptr);
			return Ret(-1);
		}
		return fn();
	}
	robust_shm_trylock_guard g(lock, kNonBlockingTryLockAttempts);
	if (!g.owns_lock()) {
		if constexpr (std::is_pointer_v<Ret>)
			return Ret(nullptr);
		return Ret(-EBUSY);
	}
	return fn();
}

// Process-local non-blocking guard over one std::atomic<bool>: try once by
// default (check owns_lock()), or wait_t on teardown/control paths, which
// sched_yield()s until the holder's short section ends. No futex, errno write,
// or allocation; wait_t is never taken in signal context or preload init.
struct atomic_try_guard {
	std::atomic<bool> &flag;
	bool owned;
	explicit atomic_try_guard(std::atomic<bool> &f) noexcept
		: flag(f), owned(!f.exchange(true, std::memory_order_acq_rel))
	{
	}
	struct wait_t {};
	atomic_try_guard(std::atomic<bool> &f, wait_t) noexcept
		: flag(f), owned(true)
	{
		while (f.exchange(true, std::memory_order_acq_rel))
			sched_yield();
	}
	~atomic_try_guard()
	{
		if (owned)
			flag.store(false, std::memory_order_release);
	}
	bool owns_lock() const noexcept { return owned; }
	atomic_try_guard(const atomic_try_guard &) = delete;
	atomic_try_guard &operator=(const atomic_try_guard &) = delete;
};

} // namespace bpftime

#endif // ROBUST_SHM_MUTEX_HPP
