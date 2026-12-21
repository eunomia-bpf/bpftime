#ifndef BPFTIME_SHM_CPP_H
#define BPFTIME_SHM_CPP_H

#include <cstddef>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string_view>
#include "bpftime_shm.h"
#include "bpftime_config.hpp"
#include <bpftime_runtime_rs.h>
#if __linux__
#include <linux/types.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif

namespace bpftime
{


enum class bpf_event_type {
	PERF_TYPE_SOFTWARE = 1,
	PERF_TYPE_TRACEPOINT = 2,

	// custom types
	BPF_TYPE_UPROBE = 6,
	BPF_TYPE_URETPROBE = 7,
	BPF_TYPE_KPROBE = 8,
	BPF_TYPE_KRETPROBE = 9,

	BPF_TYPE_UPROBE_OVERRIDE = 1008,
	BPF_TYPE_UREPLACE = 1009,
};

#define KERNEL_USER_MAP_OFFSET 1000

const int GPU_MAP_OFFSET = 1500;

// Keep the kernel IDs explicit so gaps in the supported types stay reserved.
enum class bpf_map_type {
	BPF_MAP_TYPE_UNSPEC = 0,
	BPF_MAP_TYPE_HASH = 1,
	BPF_MAP_TYPE_ARRAY = 2,
	BPF_MAP_TYPE_PROG_ARRAY = 3,
	BPF_MAP_TYPE_PERF_EVENT_ARRAY = 4,
	BPF_MAP_TYPE_PERCPU_HASH = 5,
	BPF_MAP_TYPE_PERCPU_ARRAY = 6,
	BPF_MAP_TYPE_STACK_TRACE = 7,
	BPF_MAP_TYPE_LRU_HASH = 9,
	BPF_MAP_TYPE_LRU_PERCPU_HASH = 10,
	BPF_MAP_TYPE_LPM_TRIE = 11,
	BPF_MAP_TYPE_ARRAY_OF_MAPS = 12,
	BPF_MAP_TYPE_HASH_OF_MAPS = 13,
	BPF_MAP_TYPE_QUEUE = 22,
	BPF_MAP_TYPE_STACK = 23,
	BPF_MAP_TYPE_RINGBUF = 27,
	BPF_MAP_TYPE_BLOOM_FILTER = 30,

	BPF_MAP_TYPE_KERNEL_USER_HASH =
		KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_HASH,
	BPF_MAP_TYPE_KERNEL_USER_ARRAY =
		KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_ARRAY,
	BPF_MAP_TYPE_KERNEL_USER_PERCPU_ARRAY =
		KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_PERCPU_ARRAY,
	BPF_MAP_TYPE_KERNEL_USER_PERF_EVENT_ARRAY =
		KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_PERF_EVENT_ARRAY,

	BPF_MAP_TYPE_GPU_HASH_MAP = GPU_MAP_OFFSET + BPF_MAP_TYPE_HASH,
	// GPU maps using cuMemAlloc + CUDA IPC (for x86 with IPC support)
	BPF_MAP_TYPE_PERGPUTD_ARRAY_MAP = GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY,
	BPF_MAP_TYPE_GPU_ARRAY_MAP = GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY + 1,
	BPF_MAP_TYPE_GPU_KERNEL_SHARED_ARRAY_MAP =
		GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY + 2,
	BPF_MAP_TYPE_GPU_RINGBUF_MAP = GPU_MAP_OFFSET + BPF_MAP_TYPE_RINGBUF,

	// GPU maps using POSIX SHM + cudaHostRegister (for
	// Tegra/platforms without IPC)
	BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP =
		GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY + 10,
	BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP =
		GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY + 11,

	BPF_MAP_TYPE_MAX = 2048,
};

// Only program types named by the runtime and its callers. Program creation
// accepts the full kernel type ID as an int.
enum class bpf_prog_type {
	BPF_PROG_TYPE_UNSPEC = 0,
	BPF_PROG_TYPE_SOCKET_FILTER = 1,
	BPF_PROG_TYPE_KPROBE = 2,
	BPF_PROG_TYPE_PERF_EVENT = 7,
};

// Fixed inline name capacities keep every handler relocatable and hold the
// 6144-slot table at its base 216-byte/slot footprint. Longer kprobe/attach
// names spill into the handler manager pool; past a hard limit the call
// returns -ENAMETOOLONG instead of truncating.
constexpr std::size_t BPFTIME_HANDLER_NAME_LEN = 40;
constexpr std::size_t BPFTIME_MODULE_NAME_LEN = 160;
constexpr std::size_t BPFTIME_FUNC_NAME_LEN = 128;
constexpr std::size_t BPFTIME_ATTACH_ARG_LEN = 128;
// Preallocated spill pool for rare long kprobe/attach names (mangled C++
// symbols): 32 cells of 2048 bytes, independent of the handler slots.
constexpr std::size_t BPFTIME_LONG_NAME_LEN = 2048;
constexpr std::size_t BPFTIME_LONG_NAME_SLOTS = 32;

// NUL-terminated length; nullptr is empty.
constexpr std::size_t shm_name_length(const char *src) noexcept
{
	return src ? std::string_view(src).size() : 0;
}

// Bounded NUL-terminated copy; -ENAMETOOLONG leaves the destination untouched.
template <std::size_t N>
constexpr int shm_copy_name(char (&dst)[N], const char *src) noexcept
{
	const std::size_t len = shm_name_length(src);
	if (len >= N)
		return -ENAMETOOLONG;
	std::memcpy(dst, src ? src : "", len + 1);
	return 0;
}

} // namespace bpftime

extern "C" {
// JSON import/load restore definitions, not map values or live queue state.
// The caller must quiesce the registry (no concurrent readers or writers).
// Occupied descriptors are rejected. On an operation error, the preexisting
// registry is unchanged; this is not crash recovery. Returns 0 or -1 (errno).
int bpftime_import_global_shm_from_json(const char *filename);
// export the global shared memory to json file
int bpftime_export_global_shm_to_json(const char *filename);
// import a hander to global shared memory from json string
int bpftime_import_shm_handler_from_json(int fd, const char *json_string);

}
#endif
