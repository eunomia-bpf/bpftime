#ifndef _COMMON_DEF_HPP
#define _COMMON_DEF_HPP
#include "bpftime_config.hpp"
#include <string>
#include <vector>
#if defined(__linux__)
#include <sched.h>
#include <unistd.h>
#endif
#include <boost/interprocess/shared_memory_object.hpp>

#if defined(__linux__)
// CPUs this process is actually allowed to run on. Per-cpu map tests pin
// themselves to specific CPUs, but a container/cgroup cpuset may expose a
// host with sparse or reduced affinity while sysconf(_SC_NPROCESSORS_ONLN)
// still reports the host count. Iterating only this list keeps
// sched_setaffinity targets valid; on an unrestricted system it is 0..ncpu-1.
static inline std::vector<int> allowed_test_cpus()
{
	std::vector<int> cpus;
	cpu_set_t set;
	if (sched_getaffinity(0, sizeof(set), &set) == 0) {
		for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu)
			if (CPU_ISSET(cpu, &set))
				cpus.push_back(cpu);
	}
	if (cpus.empty()) {
		int n = sysconf(_SC_NPROCESSORS_ONLN);
		for (int cpu = 0; cpu < n; ++cpu)
			cpus.push_back(cpu);
	}
	return cpus;
}
#else
static inline std::vector<int> allowed_test_cpus()
{
	std::vector<int> cpus;
	int n = sysconf(_SC_NPROCESSORS_ONLN);
	for (int cpu = 0; cpu < n; ++cpu)
		cpus.push_back(cpu);
	return cpus;
}
#endif
struct shm_remove {
	std::string filename;
	shm_remove(const std::string &&filename) : filename(filename)
	{
		boost::interprocess::shared_memory_object::remove(
			filename.c_str());
	}

	~shm_remove()
	{
		boost::interprocess::shared_memory_object::remove(
			filename.c_str());
	}
};

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

#endif
