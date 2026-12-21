// SPDX-License-Identifier: MIT
#ifndef BPFTIME_SHM_H
#define BPFTIME_SHM_H

#include <stdalign.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ebpf_inst;

enum shm_open_type {
	SHM_REMOVE_AND_CREATE,
	SHM_OPEN_ONLY,
	SHM_NO_CREATE,
	SHM_CREATE_OR_OPEN,
	SHM_CREATE_ONLY,
};

struct bpf_map_attr {
	int type;
	uint32_t key_size;
	uint32_t value_size;
	uint32_t max_ents;
	uint64_t flags;
	uint32_t ifindex;
	uint32_t btf_vmlinux_value_type_id;
	uint32_t btf_id;
	uint32_t btf_key_type_id;
	uint32_t btf_value_type_id;
	uint64_t map_extra;

	// additional fields for bpftime only
	uint32_t kernel_bpf_map_id;
	// GPU callers supply 1024 threads unless overridden.
	uint64_t gpu_thread_count;
};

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

typedef struct bpf_map_attr bpftime_map_attr;
typedef enum shm_open_type bpftime_shm_open_type;
typedef int bpftime_map_type_id;
enum { BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE = 41 };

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

#ifdef __cplusplus
extern "C" {
#endif
// JSON import/load restore definitions, not map values or live queue state.
// The caller must quiesce the registry (no concurrent readers or writers).
// Occupied descriptors are rejected. On an operation error, the preexisting
// registry is unchanged; this is not crash recovery. Returns 0 or -1 (errno).
int bpftime_import_global_shm_from_json(const char *filename);
// export the global shared memory to json file
int bpftime_export_global_shm_to_json(const char *filename);
// import a handler to global shared memory from json string
int bpftime_import_shm_handler_from_json(int fd, const char *json_string);
#ifdef __cplusplus
}
#endif
#include <bpftime_runtime_rs.h>
#endif
