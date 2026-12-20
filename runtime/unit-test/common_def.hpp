#ifndef _COMMON_DEF_HPP
#define _COMMON_DEF_HPP
#include <cerrno>
#include <optional>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#endif
#include <handler/map_handler.hpp>
#include <unistd.h>

// Shared-memory name for a test segment: the base name plus this process's
// pid. Two test processes running at once (two CI jobs on one runner, or
// tests started in parallel) then never open or remove each other's
// segment, and a segment left behind by a crashed run does not break the
// next one. Declare it before fork() when a child must open the same segment.
// It is a std::string that also converts to const char *, so it is used
// wherever a fixed name was.
struct test_shm_name : std::string {
	explicit test_shm_name(const char *base)
		: std::string(std::string(base) + "-" + std::to_string(getpid()))
	{
	}
	operator const char *() const
	{
		return c_str();
	}
};

// Number of online processors, with an explicit failure instead of a silent
// -1 that would otherwise wrap into a huge uint32_t at the call sites.
static inline uint32_t online_cpu_count()
{
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	if (n < 0)
		throw std::runtime_error(
			std::string("sysconf(_SC_NPROCESSORS_ONLN) failed: ") +
			std::strerror(errno));
	return static_cast<uint32_t>(n);
}

#if defined(__linux__)
// CPUs this process is actually allowed to run on. Per-cpu map tests pin
// themselves to specific CPUs, but a container/cgroup cpuset may expose a
// host with sparse or reduced affinity while sysconf(_SC_NPROCESSORS_ONLN)
// still reports the host count. Iterating only this list keeps
// sched_setaffinity targets valid; on an unrestricted system it is 0..ncpu-1.
//
// The mask is allocated dynamically from _SC_NPROCESSORS_CONF instead of a
// fixed-size cpu_set_t: a kernel affinity mask wider than CPU_SETSIZE makes
// the fixed syscall fail with EINVAL, and silently falling back to the
// sysconf list would recreate the original restricted-affinity test failure.
// Any setup error is reported with a diagnostic rather than guessed at.
static inline std::vector<int> allowed_test_cpus()
{
	long conf = sysconf(_SC_NPROCESSORS_CONF);
	if (conf < 0)
		throw std::runtime_error(
			std::string("sysconf(_SC_NPROCESSORS_CONF) failed: ") +
			std::strerror(errno));
	const int max_cpus = static_cast<int>(conf);
	const size_t set_size = CPU_ALLOC_SIZE(max_cpus);
	cpu_set_t *set = CPU_ALLOC(max_cpus);
	if (set == nullptr)
		throw std::runtime_error(
			"CPU_ALLOC failed: cannot allocate affinity mask");
	if (sched_getaffinity(0, set_size, set) != 0) {
		int err = errno;
		CPU_FREE(set);
		throw std::runtime_error(
			std::string("sched_getaffinity failed: ") +
			std::strerror(err));
	}
	std::vector<int> cpus;
	for (int cpu = 0; cpu < max_cpus; ++cpu) {
		if (CPU_ISSET_S(cpu, set_size, set))
			cpus.push_back(cpu);
	}
	CPU_FREE(set);
	if (cpus.empty())
		throw std::runtime_error(
			"sched_getaffinity returned an empty CPU set");
	return cpus;
}
#else
static inline std::vector<int> allowed_test_cpus()
{
	std::vector<int> cpus;
	uint32_t n = online_cpu_count();
	for (uint32_t cpu = 0; cpu < n; ++cpu)
		cpus.push_back(static_cast<int>(cpu));
	return cpus;
}
#endif
namespace bpftime
{
struct shm_remove {
	std::string filename;
	explicit shm_remove(const std::string &name) : filename(name)
	{
		managed_shared_memory::remove(filename.c_str());
	}
	~shm_remove()
	{
		managed_shared_memory::remove(filename.c_str());
	}
};
} // namespace bpftime
using bpftime::shm_remove;

struct env_var_guard {
	const char *name;
	std::optional<std::string> previous;
	explicit env_var_guard(const char *key) : name(key)
	{
		if (auto *s = getenv(key))
			previous = s;
	}
	void set(const std::string &value)
	{
		if (setenv(name, value.c_str(), 1))
			throw std::runtime_error(name);
	}
	~env_var_guard()
	{
		if (previous)
			setenv(name, previous->c_str(), 1);
		else
			unsetenv(name);
	}
};

struct test_global_shm {
	env_var_guard env{ "BPFTIME_GLOBAL_SHM_NAME" };
	shm_remove remover;
	explicit test_global_shm(const char *base)
		: remover(test_shm_name(base))
	{
		env.set(remover.filename);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_CREATE_ONLY);
	}
	~test_global_shm()
	{
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
	}
};

// A create-only managed segment with a unique pid-suffixed name, removed both
// before construction and on teardown. Replaces per-test name+remover+segment
// boilerplate; the segment is exposed through the `shm` member.
struct test_managed_shm {
	test_shm_name name;
	shm_remove remover;
	bpftime::managed_shared_memory shm;
	test_managed_shm(const char *base, size_t bytes)
		: name(base), remover(name),
		  shm(bpftime::create_only, name.c_str(), bytes)
	{
	}
};

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

// Thin drivers over the no_std Rust ringbuf C ABI for the ringbuf unit tests,
// taking the same self-healing reserve lock as the production C API.
namespace ringbuf_test
{
static inline void *reserve(bpftime::ringbuf_map_impl &m, size_t size, int fd)
{
	bpftime::robust_shm_lock_guard guard(m.reserve_lock, "test reserve");
	if (!guard.owns_lock()) {
		errno = EBUSY;
		return nullptr;
	}
	int err = 0;
	void *sample = bpftime_rs_ringbuf_reserve(m.data.get(), m.consumer_pos.get(),
						 m.producer_pos.get(), m.max_ent,
						 size, fd, &err);
	if (sample == nullptr && err != 0)
		errno = -err;
	return sample;
}
static inline void submit(bpftime::ringbuf_map_impl &m, void *sample, bool discard)
{
	(void)bpftime_rs_ringbuf_submit(m.data.get(), m.max_ent, sample,
					 discard ? 1 : 0);
}
static inline int fetch(bpftime::ringbuf_map_impl &m,
			int (*cb)(void *, void *, size_t), void *ctx)
{
	return bpftime_rs_ringbuf_fetch(m.data.get(), m.producer_pos.get(),
					m.consumer_pos.get(), m.max_ent, cb, ctx);
}
static inline bool has_data(bpftime::ringbuf_map_impl &m)
{
	return bpftime_rs_ringbuf_has_data(m.data.get(), m.consumer_pos.get(),
					   m.producer_pos.get(), m.max_ent) != 0;
}
} // namespace ringbuf_test
// LPM trie tests exercise the no_std Rust C ABI directly. Writers take the
// storage's recovering robust lock so a dead writer never poisons later
// operations; lookups stay lock-free, exactly as production does.

static inline long lpm_update(bpftime::lpm_trie_storage *trie, const void *key,
			      const void *value, uint64_t flags,
			      bool blocking = true)
{
	return bpftime::with_robust_shm_lock(
		true, blocking, trie->write_lock,
		[&]() -> long {
			return bpftime_runtime_rs_lpm_update(
				trie->pool.data(), key, value, flags);
		},
		"lpm_trie");
}

static inline long lpm_delete(bpftime::lpm_trie_storage *trie, const void *key,
			      bool blocking = true)
{
	return bpftime::with_robust_shm_lock(
		true, blocking, trie->write_lock,
		[&]() -> long {
			return bpftime_runtime_rs_lpm_delete(trie->pool.data(),
							     key);
		},
		"lpm_trie");
}

static inline void *lpm_lookup(bpftime::lpm_trie_storage *trie, const void *key)
{
	return bpftime_runtime_rs_lpm_lookup(trie->pool.data(), key, nullptr);
}

static inline uint64_t lpm_entries(bpftime::lpm_trie_storage *trie)
{
	return bpftime_runtime_rs_lpm_entry_count(trie->pool.data());
}

#endif
