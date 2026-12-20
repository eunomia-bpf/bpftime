#ifndef BPFTIME_SHM_CPP_H
#define BPFTIME_SHM_CPP_H

#include <cstddef>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <string_view>
#include "bpftime_shm.h"
#if __linux__
#include <linux/types.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif

namespace bpftime
{

class managed_shared_memory;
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

struct runtime_config;
// Read the server's configuration after shared memory initialization.
const runtime_config &bpftime_get_runtime_config();
void bpftime_set_runtime_config(runtime_config &&cfg);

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

// Weak entry points to the Linux-only attach/kernel_user_map_impl library,
// the only component that links libbpf. The runtime defines a one-line
// fallback for each; when the attach library is linked its strong definitions
// win, and a libbpf-free or macOS build keeps the fallbacks with no extra
// dependency, so libruntime.a never names a libbpf symbol.

// Construct a kernel-user map of attr.type in the caller-provided shared
// segment for handler slot id. Returns the SHM-resident implementation, or
// nullptr with a negative errno in *err_out. The runtime publishes the pointer
// itself, so no handler internals cross this boundary.
void *bpftime_kernel_user_map_alloc(int id, const char *name, bpf_map_attr attr,
				    managed_shared_memory &memory,
				    int *err_out) noexcept;
// map_type is the bpf_map_type value selecting the concrete implementation.
void bpftime_kernel_user_map_free(int map_type, void *impl,
				  managed_shared_memory &memory) noexcept;
void *bpftime_kernel_user_map_lookup(int map_type, void *impl,
				     const void *key) noexcept;
long bpftime_kernel_user_map_update(int map_type, void *impl, const void *key,
				    const void *value, uint64_t flags) noexcept;
long bpftime_kernel_user_map_delete(int map_type, void *impl,
				    const void *key) noexcept;
int bpftime_kernel_user_map_next_key(int map_type, void *impl, const void *key,
				     void *next_key) noexcept;
// Push into a kernel-shared perf event array; 0 or a negative errno.
long bpftime_kernel_user_perf_output(void *impl, const void *buf,
				     unsigned long size) noexcept;
// Run BPF_PROG_TEST_RUN against a kernel program fd for a tail call.
long bpftime_kernel_prog_test_run(int prog_fd, const void *ctx_in,
				  unsigned long ctx_size,
				  unsigned long *retval) noexcept;
// Resolve task_struct layout from kernel BTF. Returns false when BTF is
// unavailable, leaving the caller on its conservative defaults.
bool bpftime_resolve_kernel_task_layout(unsigned long *task_size,
					long *tpbase_offset, long *pid_offset,
					long *tgid_offset) noexcept;

} // namespace bpftime

extern "C" {
// Cached byte offset of the thread-pointer slot in the synthetic
// task_struct; fixed fallback when kernel BTF is unusable, -1 elsewhere.
long bpftime_get_current_task_tpbase_offset() noexcept;

// JSON import/load restore definitions, not map values or live queue state.
// The caller must quiesce the registry (no concurrent readers or writers).
// Occupied descriptors are rejected. On an operation error, the preexisting
// registry is unchanged; this is not crash recovery. Returns 0 or -1 (errno).
int bpftime_import_global_shm_from_json(const char *filename);
// export the global shared memory to json file
int bpftime_export_global_shm_to_json(const char *filename);
// import a hander to global shared memory from json string
int bpftime_import_shm_handler_from_json(int fd, const char *json_string);

// Explicit-access-origin variants of the map element shims. from_syscall
// must be true for an intercepted bpf() syscall (subject to the
// BPF_F_RDONLY/BPF_F_WRONLY fd-mode checks) and false for a BPF program
// helper request, including GPU program requests relayed through
// cuda_shared_mem, which are not restricted by those fd flags.
const void *bpftime_map_lookup_elem_with_origin(int fd, const void *key,
						bool from_syscall);
long bpftime_map_update_elem_with_origin(int fd, const void *key,
					 const void *value, uint64_t flags,
					 bool from_syscall);
long bpftime_map_delete_elem_with_origin(int fd, const void *key,
					 bool from_syscall);

void *bpftime_get_ringbuf_consumer_page(int ringbuf_fd);
void *bpftime_get_ringbuf_producer_page(int ringbuf_fd);

int bpftime_poll_from_ringbuf(int rb_fd, void *ctx,
			      int (*cb)(void *, void *, size_t));

int bpftime_is_ringbuf_map(int fd);
int bpftime_is_array_map(int fd);
int bpftime_is_perf_event_fd(int fd);
int bpftime_is_prog_fd(int fd);
// Bump the async tail-call prog-array generation; called by the no_std Rust
// array map after a PROG_ARRAY update/delete so stale tail calls are detected.
void bpftime_bump_async_prog_array_gen(void);
int bpftime_is_map_fd(int fd);
int bpftime_is_map_referenced_by_prog(int fd);
int bpftime_is_prog_array(int fd);

void *bpftime_get_array_map_raw_data(int fd);

void *bpftime_ringbuf_reserve(int fd, uint64_t size);
void bpftime_ringbuf_submit(int fd, void *data, int discard);
uint64_t bpftime_ringbuf_query(int fd, uint64_t flags);

int bpftime_add_software_perf_event(int cpu, int32_t sample_type,
				    int64_t config);
int bpftime_add_software_perf_event_at(int fd, int cpu, int32_t sample_type,
				       int64_t config);
int bpftime_configure_software_perf_event(int fd,
					  uint64_t sample_period_or_freq,
					  bool is_freq, int target_pid,
					  bool initially_enabled);
int bpftime_is_software_perf_event(int fd);
void *bpftime_get_software_perf_event_raw_buffer(int fd, size_t expected_size,
						 int *err_out = nullptr);
int bpftime_perf_event_output(int fd, const void *buf, size_t sz);
int bpftime_shared_perf_event_output(int map_fd, const void *buf, size_t sz);
int bpftime_add_ureplace_or_override(int fd, int pid, const char *name,
				     uint64_t offset, bool is_replace);

int bpftime_get_current_thread_cookie(uint64_t *out);

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
int bpftime_poll_gpu_ringbuf_map(int mapfd, void *ctx,
				 void (*)(const void *, uint64_t, void *));
#endif
int bpftime_translate_shared_map_type_to_kernel_map_type(int ty);
}

#endif // BPFTIME_SHM_CPP_H
