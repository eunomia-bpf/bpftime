#ifndef BPFTIME_SHM_CPP_H
#define BPFTIME_SHM_CPP_H

#include "bpftime_config.hpp"
#include <boost/interprocess/interprocess_fwd.hpp>
#include <cstddef>
#include <boost/interprocess/containers/vector.hpp>
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>
#if __linux__
#include <linux/types.h>
#elif __APPLE__
#include "bpftime_epoll.h"
#endif

extern "C" {
struct ebpf_inst;
}

namespace bpftime
{

struct bpf_map_attr {
	int type = 0;
	uint32_t key_size = 0;
	uint32_t value_size = 0;
	uint32_t max_ents = 0;
	uint64_t flags = 0;
	uint32_t ifindex = 0;
	uint32_t btf_vmlinux_value_type_id = 0;
	uint32_t btf_id = 0;
	uint32_t btf_key_type_id = 0;
	uint32_t btf_value_type_id = 0;
	uint64_t map_extra = 0;

	// additional fields for bpftime only
	uint32_t kernel_bpf_map_id = 0;
	// Default maximum GPU "thread" count used when sizing GPU maps.
	// A smaller default keeps shared memory usage reasonable; users can
	// override via BPFTIME_MAP_GPU_THREAD_COUNT when needed.
	uint64_t gpu_thread_count = 1024;
};

enum class bpf_event_type {
	PERF_TYPE_HARDWARE = 0,
	PERF_TYPE_SOFTWARE = 1,
	PERF_TYPE_TRACEPOINT = 2,
	PERF_TYPE_HW_CACHE = 3,
	PERF_TYPE_RAW = 4,
	PERF_TYPE_BREAKPOINT = 5,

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

enum class bpf_map_type {
	BPF_MAP_TYPE_UNSPEC,
	BPF_MAP_TYPE_HASH,
	BPF_MAP_TYPE_ARRAY,
	BPF_MAP_TYPE_PROG_ARRAY,
	BPF_MAP_TYPE_PERF_EVENT_ARRAY,
	BPF_MAP_TYPE_PERCPU_HASH,
	BPF_MAP_TYPE_PERCPU_ARRAY,
	BPF_MAP_TYPE_STACK_TRACE,
	BPF_MAP_TYPE_CGROUP_ARRAY,
	BPF_MAP_TYPE_LRU_HASH,
	BPF_MAP_TYPE_LRU_PERCPU_HASH,
	BPF_MAP_TYPE_LPM_TRIE,
	BPF_MAP_TYPE_ARRAY_OF_MAPS,
	BPF_MAP_TYPE_HASH_OF_MAPS,
	BPF_MAP_TYPE_DEVMAP,
	BPF_MAP_TYPE_SOCKMAP,
	BPF_MAP_TYPE_CPUMAP,
	BPF_MAP_TYPE_XSKMAP,
	BPF_MAP_TYPE_SOCKHASH,
	BPF_MAP_TYPE_CGROUP_STORAGE_DEPRECATED,
	/* BPF_MAP_TYPE_CGROUP_STORAGE is available to bpf programs
	 * attaching to a cgroup. The newer BPF_MAP_TYPE_CGRP_STORAGE is
	 * available to both cgroup-attached and other progs and
	 * supports all functionality provided by
	 * BPF_MAP_TYPE_CGROUP_STORAGE. So mark
	 * BPF_MAP_TYPE_CGROUP_STORAGE deprecated.
	 */
	BPF_MAP_TYPE_CGROUP_STORAGE = BPF_MAP_TYPE_CGROUP_STORAGE_DEPRECATED,
	BPF_MAP_TYPE_REUSEPORT_SOCKARRAY,
	BPF_MAP_TYPE_PERCPU_CGROUP_STORAGE,
	BPF_MAP_TYPE_QUEUE,
	BPF_MAP_TYPE_STACK,
	BPF_MAP_TYPE_SK_STORAGE,
	BPF_MAP_TYPE_DEVMAP_HASH,
	BPF_MAP_TYPE_STRUCT_OPS,
	BPF_MAP_TYPE_RINGBUF,
	BPF_MAP_TYPE_INODE_STORAGE,
	BPF_MAP_TYPE_TASK_STORAGE,
	BPF_MAP_TYPE_BLOOM_FILTER,
	BPF_MAP_TYPE_USER_RINGBUF,
	BPF_MAP_TYPE_CGRP_STORAGE,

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

	// GPU maps using boost::interprocess + cudaHostRegister (for Tegra/platforms without IPC)
	BPF_MAP_TYPE_PERGPUTD_ARRAY_HOST_MAP = GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY + 10,
	BPF_MAP_TYPE_GPU_ARRAY_HOST_MAP = GPU_MAP_OFFSET + BPF_MAP_TYPE_ARRAY + 11,

	BPF_MAP_TYPE_MAX = 2048,
};

enum class shm_open_type {
	SHM_REMOVE_AND_CREATE,
	SHM_OPEN_ONLY,
	SHM_NO_CREATE,
	SHM_CREATE_OR_OPEN,
	SHM_CREATE_ONLY,
};

enum class bpf_prog_type {
	BPF_PROG_TYPE_UNSPEC,
	BPF_PROG_TYPE_SOCKET_FILTER,
	BPF_PROG_TYPE_KPROBE,
	BPF_PROG_TYPE_SCHED_CLS,
	BPF_PROG_TYPE_SCHED_ACT,
	BPF_PROG_TYPE_TRACEPOINT,
	BPF_PROG_TYPE_XDP,
	BPF_PROG_TYPE_PERF_EVENT,
	BPF_PROG_TYPE_CGROUP_SKB,
	BPF_PROG_TYPE_CGROUP_SOCK,
	BPF_PROG_TYPE_LWT_IN,
	BPF_PROG_TYPE_LWT_OUT,
	BPF_PROG_TYPE_LWT_XMIT,
	BPF_PROG_TYPE_SOCK_OPS,
	BPF_PROG_TYPE_SK_SKB,
	BPF_PROG_TYPE_CGROUP_DEVICE,
	BPF_PROG_TYPE_SK_MSG,
	BPF_PROG_TYPE_RAW_TRACEPOINT,
	BPF_PROG_TYPE_CGROUP_SOCK_ADDR,
	BPF_PROG_TYPE_LWT_SEG6LOCAL,
	BPF_PROG_TYPE_LIRC_MODE2,
	BPF_PROG_TYPE_SK_REUSEPORT,
	BPF_PROG_TYPE_FLOW_DISSECTOR,
	BPF_PROG_TYPE_CGROUP_SYSCTL,
	BPF_PROG_TYPE_RAW_TRACEPOINT_WRITABLE,
	BPF_PROG_TYPE_CGROUP_SOCKOPT,
	BPF_PROG_TYPE_TRACING,
	BPF_PROG_TYPE_STRUCT_OPS,
	BPF_PROG_TYPE_EXT,
	BPF_PROG_TYPE_LSM,
	BPF_PROG_TYPE_SK_LOOKUP,
	BPF_PROG_TYPE_SYSCALL, /* a program that can execute syscalls */
	BPF_PROG_TYPE_NETFILTER,
};

extern const shm_open_type global_shm_open_type;

// Get the runtime config in the shared memory.
// The shared memory should be initialized before calling this function.
// This should be called by the agent side instead of the server side.
const bpftime::runtime_config &bpftime_get_runtime_config();

// Set the runtime config in the shared memory.
void bpftime_set_runtime_config(struct bpftime::runtime_config &&cfg);

// Map ops for register external map types and operations
//
// The map ops will be store in each process, it's not in global shared memory
// Once the map operates on non-builtin map type, it will find the map ops
// in the map ops table and call the corresponding functions.
struct bpftime_map_ops {
	// initialize the map
	int (*alloc_map)(int id, const char *name, bpf_map_attr attr);
	// free the map
	void (*map_free)(int id);
	// lookup the elem
	void *(*elem_lookup)(int id, const void *key, bool from_syscall);
	// update the elem
	long (*elem_update)(int id, const void *key, const void *value,
			    uint64_t flags, bool from_syscall);
	// delete the elem
	long (*elem_delete)(int id, const void *key, bool from_syscall);
	// get the next key
	int (*map_get_next_key)(int id, const void *key, void *next_key,
				bool from_syscall);
};

// register new map ops
//
// External map ops needs the syscall-server is running with the map ops
// enabled.
int bpftime_register_map_ops(int map_type, bpftime_map_ops *ops);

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
	std::size_t len = 0;
	if (src)
		while (src[len])
			++len;
	return len;
}

// Bounded NUL-terminated copy; -ENAMETOOLONG leaves the destination untouched.
template <std::size_t N>
constexpr int shm_copy_name(char (&dst)[N], const char *src) noexcept
{
	const std::size_t len = shm_name_length(src);
	if (len >= N)
		return -ENAMETOOLONG;
	std::memcpy(dst, src, len + 1);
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
void *bpftime_kernel_user_map_alloc(
	int id, const char *name, bpf_map_attr attr,
	boost::interprocess::managed_shared_memory &memory,
	int *err_out) noexcept;
// map_type is the bpf_map_type value selecting the concrete implementation.
void bpftime_kernel_user_map_free(
	int map_type, void *impl,
	boost::interprocess::managed_shared_memory &memory) noexcept;
void *bpftime_kernel_user_map_lookup(int map_type, void *impl,
				     const void *key) noexcept;
long bpftime_kernel_user_map_update(int map_type, void *impl,
				    const void *key, const void *value,
				    uint64_t flags) noexcept;
long bpftime_kernel_user_map_delete(int map_type, void *impl,
				    const void *key) noexcept;
int bpftime_kernel_user_map_next_key(int map_type, void *impl,
				     const void *key, void *next_key) noexcept;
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

// One layout decision is shared by current-task writes and fallback BTF.
struct current_task_btf_layout {
	bool use_host_btf;
	uint32_t pid_off;
	uint32_t tgid_off;
	uint32_t tpbase_off;
};
bool bpftime_current_task_btf_resolving() noexcept;
current_task_btf_layout
bpftime_resolve_current_task_btf_layout() noexcept;

} // namespace bpftime

extern "C" {
// initialize the global shared memory for store bpf progs and maps
void bpftime_initialize_global_shm(bpftime::shm_open_type type);
// destroy the global shared memory data structure
//
// Note: this will NO remove the global shared memory from system
// 	 use bpftime_remove_global_shm() to remove the global shared memory
void bpftime_destroy_global_shm();
// remove the global shared memory from system
void bpftime_remove_global_shm();
// true while the global SHM segment is constructed/mapped; backed by an
// ordinary .bss flag, so it stays readable during process teardown after the
// segment itself has been unmapped. Used to make atexit cleanup teardown-safe.
bool bpftime_global_shm_is_initialized();

// Byte offset of the thread pointer in the current task storage.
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

// Mirrors the kernel's `enum bpf_attach_type` value for BPF_PERF_EVENT.
// Defined here (rather than pulling in <linux/bpf.h>) so the value has a single
// source usable from the cross-platform shm/handler code, which also builds on
// non-Linux targets.
constexpr __u32 BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE = 41;

/* struct used by BPF_LINK_CREATE command */
struct bpf_link_create_args {
	union {
		__u32 prog_fd; /* eBPF program to attach */
		__u32 map_fd; /* struct_ops to attach */
	};
	union {
		__u32 target_fd; /* object to attach to */
		__u32 target_ifindex; /* target ifindex */
	};
	__u32 attach_type; /* attach type */
	__u32 flags; /* extra flags */
	union {
		__u32 target_btf_id; /* btf_id of target to attach to */
		struct {
			__aligned_u64 iter_info; /* extra bpf_iter_link_info */
			__u32 iter_info_len; /* iter_info length */
		};
		struct {
			/* black box user-provided value passed through
			 * to BPF program at the execution time and
			 * accessible through bpf_get_attach_cookie() BPF helper
			 */
			__u64 bpf_cookie;
		} perf_event;
		struct {
			__u32 flags;
			__u32 cnt;
			__aligned_u64 syms;
			__aligned_u64 addrs;
			__aligned_u64 cookies;
		} kprobe_multi;
		struct {
			/* this is overlaid with the target_btf_id above. */
			__u32 target_btf_id;
			/* black box user-provided value passed through
			 * to BPF program at the execution time and
			 * accessible through bpf_get_attach_cookie() BPF helper
			 */
			__u64 cookie;
		} tracing;
		struct {
			__u32 pf;
			__u32 hooknum;
			__s32 priority;
			__u32 flags;
		} netfilter;
	};
};

// create a bpf link in the global shared memory
//
// @param[fd]: fd is the fd allocated by the kernel. if fd is -1, then the
// function will allocate a new perf event fd.
int bpftime_link_create(int fd, struct bpf_link_create_args *args);

// create a bpf prog in the global shared memory
//
// @param[fd]: fd is the fd allocated by the kernel. if fd is -1, then the
// function will allocate a new perf event fd.
int bpftime_progs_create(int fd, const ebpf_inst *insn, size_t insn_cnt,
			 const char *prog_name, int prog_type);

// create a bpf map in the global shared memory
//
// @param[fd]: fd is the fd allocated by the kernel. if fd is -1, then the
// function will allocate a new perf event fd.
int bpftime_maps_create(int fd, const char *name, bpftime::bpf_map_attr attr);
// duplicate a bpf map in the global shared memory
//
// @param[oldfd]: the fd of the map to be duplicated
// @param[newfd]: the fd of the new map
//
// @return: the fd of the new map
int bpftime_maps_dup(int oldfd, int newfd);
// get the bpf map info from the global shared memory
int bpftime_map_get_info(int fd, bpftime::bpf_map_attr *out_attr,
			 const char **out_name, bpftime::bpf_map_type *type);

// get the map value size from the global shared memory by fd
uint32_t bpftime_map_value_size_from_syscall(int fd);

// Map element shims below return 0 on success or a negative -errno code on
// failure without mutating host errno (only legacy unmigrated backends such as
// stack_trace and GPU maps still report -1 + errno).
// use from bpf syscall to get the next key
int bpftime_map_get_next_key(int fd, const void *key, void *next_key);
// use from bpf syscall to lookup the elem
const void *bpftime_map_lookup_elem(int fd, const void *key);
// use from bpf syscall to update the elem
long bpftime_map_update_elem(int fd, const void *key, const void *value,
			     uint64_t flags);
// use from bpf syscall to delete the elem
long bpftime_map_delete_elem(int fd, const void *key);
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

// use from bpf syscall to look up and delete the elem: keyed for the hash
// map types, keyless (a pop) for queue/stack maps
long bpftime_map_lookup_and_delete_elem(int fd, const void *key, void *value);

// Queue/stack map helper functions for push/pop/peek operations
long bpftime_map_push_elem(int fd, const void *value, uint64_t flags);

long bpftime_map_pop_elem(int fd, void *value);

long bpftime_map_peek_elem(int fd, void *value);

// create uprobe in the global shared memory
//
// @param[fd]: fd is the fd allocated by the kernel. if fd is -1, then the
// function will allocate a new perf event fd.
int bpftime_uprobe_create(int fd, int pid, const char *name, uint64_t offset,
			  bool retprobe, size_t ref_ctr_off);
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
// Create a rocm attach probe entry
int bpftime_rocm_attach_create(int fd, const char *func_name, bool retprobe);
#endif
// create kprobe in the global shared memory
//
// @param[fd]: fd is the fd allocated by the kernel. if fd is -1, then the
// function will allocate a new perf event fd.
int bpftime_kprobe_create(int fd, const char *func_name, uint64_t addr,
			  bool retprobe, size_t ref_ctr_off);
// create tracepoint in the global shared memory
//
// @param[fd]: fd is the fd allocated by the kernel. if fd is -1, then the
// function will allocate a new perf event fd.
int bpftime_tracepoint_create(int fd, int pid, int32_t tp_id);

// enable the perf event
int bpftime_perf_event_enable(int fd);

// disable the perf event
int bpftime_perf_event_disable(int fd);

int bpftime_attach_perf_to_bpf(int perf_fd, int bpf_fd);
int bpftime_attach_perf_to_bpf_with_cookie(int perf_fd, int bpf_fd,
					   uint64_t cookie);

void *bpftime_get_ringbuf_consumer_page(int ringbuf_fd);
void *bpftime_get_ringbuf_producer_page(int ringbuf_fd);

int bpftime_poll_from_ringbuf(int rb_fd, void *ctx,
			      int (*cb)(void *, void *, size_t));

int bpftime_is_ringbuf_map(int fd);
int bpftime_is_array_map(int fd);
int bpftime_is_perf_event_fd(int fd);
int bpftime_is_prog_fd(int fd);
int bpftime_is_map_fd(int fd);
int bpftime_is_map_referenced_by_prog(int fd);
int bpftime_is_prog_array(int fd);

void *bpftime_get_array_map_raw_data(int fd);

void bpftime_close(int fd);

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

int bpftime_add_custom_perf_event(int type, const char *attach_argument);
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
int bpftime_poll_gpu_ringbuf_map(int mapfd, void *ctx,
				 void (*)(const void *, uint64_t, void *));
#endif
int bpftime_translate_shared_map_type_to_kernel_map_type(int ty);

}

#endif // BPFTIME_SHM_CPP_H
