// SPDX-License-Identifier: MIT
#ifndef BPFTIME_SHM_H
#define BPFTIME_SHM_H

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ebpf_inst;

#ifdef __cplusplus
#define BPFTIME_SHM_INIT(v) = v
namespace bpftime
{
enum class bpf_map_type;
enum class shm_open_type {
#else
#define BPFTIME_SHM_INIT(v)
enum shm_open_type {
#endif
	SHM_REMOVE_AND_CREATE,
	SHM_OPEN_ONLY,
	SHM_NO_CREATE,
	SHM_CREATE_OR_OPEN,
	SHM_CREATE_ONLY,
};

struct bpf_map_attr {
	int type BPFTIME_SHM_INIT(0);
	uint32_t key_size BPFTIME_SHM_INIT(0);
	uint32_t value_size BPFTIME_SHM_INIT(0);
	uint32_t max_ents BPFTIME_SHM_INIT(0);
	uint64_t flags BPFTIME_SHM_INIT(0);
	uint32_t ifindex BPFTIME_SHM_INIT(0);
	uint32_t btf_vmlinux_value_type_id BPFTIME_SHM_INIT(0);
	uint32_t btf_id BPFTIME_SHM_INIT(0);
	uint32_t btf_key_type_id BPFTIME_SHM_INIT(0);
	uint32_t btf_value_type_id BPFTIME_SHM_INIT(0);
	uint64_t map_extra BPFTIME_SHM_INIT(0);

	// additional fields for bpftime only
	uint32_t kernel_bpf_map_id BPFTIME_SHM_INIT(0);
	// Default maximum GPU "thread" count used when sizing GPU maps.
	// A smaller default keeps shared memory usage reasonable; users can
	// override via BPFTIME_MAP_GPU_THREAD_COUNT when needed.
	uint64_t gpu_thread_count BPFTIME_SHM_INIT(1024);
};

#undef BPFTIME_SHM_INIT

// Register process-local callbacks for external map types. The server
// must enable external maps before dispatching operations to these callbacks.
struct bpftime_map_ops {
	int (*alloc_map)(int id, const char *name, struct bpf_map_attr attr);
	void (*map_free)(int id);
	void *(*elem_lookup)(int id, const void *key, bool from_syscall);
	long (*elem_update)(int id, const void *key, const void *value,
			    uint64_t flags, bool from_syscall);
	long (*elem_delete)(int id, const void *key, bool from_syscall);
	int (*map_get_next_key)(int id, const void *key, void *next_key,
				bool from_syscall);
};

#ifdef __cplusplus
} // namespace bpftime
using bpftime_map_attr = bpftime::bpf_map_attr;
using bpftime_shm_open_type = bpftime::shm_open_type;
using bpftime_map_type_id = bpftime::bpf_map_type;
extern "C" {
#else
typedef struct bpf_map_attr bpftime_map_attr;
typedef enum shm_open_type bpftime_shm_open_type;
typedef int bpftime_map_type_id;
#endif

// On failure bpftime_global_shm_is_initialized() stays false.
#ifdef __cplusplus
constexpr uint32_t BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE = 41;
#else
enum { BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE = 41 };
#endif

/* struct used by BPF_LINK_CREATE command */
struct bpf_link_create_args {
	union {
		uint32_t prog_fd; /* eBPF program to attach */
		uint32_t map_fd; /* struct_ops to attach */
	};
	union {
		uint32_t target_fd; /* object to attach to */
		uint32_t target_ifindex; /* target ifindex */
	};
	uint32_t attach_type; /* attach type */
	uint32_t flags; /* extra flags */
	union {
		uint32_t target_btf_id; /* btf_id of target to attach to */
		struct {
			alignas(8) uint64_t iter_info;
			uint32_t iter_info_len; /* iter_info length */
		};
		struct {
			/* User cookie returned by bpf_get_attach_cookie(). */
			uint64_t bpf_cookie;
		} perf_event;
		struct {
			uint32_t flags;
			uint32_t cnt;
			alignas(8) uint64_t syms;
			uint64_t addrs;
			uint64_t cookies;
		} kprobe_multi;
		struct {
			/* this is overlaid with the target_btf_id above. */
			uint32_t target_btf_id;
			/* User cookie returned by bpf_get_attach_cookie(). */
			uint64_t cookie;
		} tracing;
		struct {
			uint32_t pf;
			uint32_t hooknum;
			int32_t priority;
			uint32_t flags;
		} netfilter;
	};
};

// Creation calls accept a caller-supplied fd or -1 to allocate a new slot.
// Link and duplication errors are negative codes, independent of host errno.
#ifdef __cplusplus
}
#endif
#include <bpftime_runtime_rs.h>
#endif
