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
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include <unistd.h>

// A probe patches one address. Optimized callers must use that exact body.
#if __has_attribute(noipa)
#define BPFTIME_TEST_PROBE_TARGET __attribute__((noipa))
#else
#define BPFTIME_TEST_PROBE_TARGET __attribute__((noinline))
#endif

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
		bpftime_rs_shm_remove(filename.c_str());
	}
	~shm_remove()
	{
		bpftime_rs_shm_remove(filename.c_str());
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


#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)
#endif
