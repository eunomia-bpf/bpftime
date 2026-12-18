#ifndef _COMMON_DEF_HPP
#define _COMMON_DEF_HPP
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif
#include "bpftime_flat_shm.hpp"
#include <unistd.h>
#include <utility>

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

#if defined(__linux__)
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
static inline uint32_t online_cpu_count()
{
	long n = sysconf(_SC_NPROCESSORS_ONLN);
	if (n < 0)
		throw std::runtime_error(
			std::string("sysconf(_SC_NPROCESSORS_ONLN) failed: ") +
			std::strerror(errno));
	return static_cast<uint32_t>(n);
}

static inline std::vector<int> allowed_test_cpus()
{
	std::vector<int> cpus;
	uint32_t n = online_cpu_count();
	for (uint32_t cpu = 0; cpu < n; ++cpu)
		cpus.push_back(static_cast<int>(cpu));
	return cpus;
}
#endif
struct shm_remove {
	std::string filename;
	shm_remove(const std::string &filename) : filename(filename)
	{
		bpftime::shm_remove_segment(filename.c_str());
	}

	~shm_remove()
	{
		bpftime::shm_remove_segment(filename.c_str());
	}
};

namespace bpftime_test_detail
{
template <typename F> struct scope_exit_guard {
	F fn;
	~scope_exit_guard() { fn(); }
};
struct scope_exit_maker {
	template <typename F> scope_exit_guard<F> operator+(F &&f) const
	{
		return { std::forward<F>(f) };
	}
};
} // namespace bpftime_test_detail
#define BPFTIME_SCOPE_EXIT_CAT2(a, b) a##b
#define BPFTIME_SCOPE_EXIT_CAT(a, b) BPFTIME_SCOPE_EXIT_CAT2(a, b)
#define BPFTIME_SCOPE_EXIT_ALL(capture)                                        \
	auto BPFTIME_SCOPE_EXIT_CAT(_bpftime_scope_exit_, __LINE__) =          \
		::bpftime_test_detail::scope_exit_maker{} + [capture]()

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

#endif
