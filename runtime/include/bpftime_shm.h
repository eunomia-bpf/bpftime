// SPDX-License-Identifier: MIT
#ifndef BPFTIME_SHM_H
#define BPFTIME_SHM_H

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

typedef struct bpf_map_attr bpftime_map_attr;
typedef enum shm_open_type bpftime_shm_open_type;
typedef int bpftime_map_type_id;
enum { BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE = 41 };

/* struct used by BPF_LINK_CREATE command */
struct bpf_link_create_args {
	uint32_t prog_fd;
	uint32_t target_fd;
	uint32_t attach_type;
	uint32_t flags;
	struct {
		uint64_t bpf_cookie;
	} perf_event;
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
#ifdef __cplusplus
}
#endif
#include <bpftime_runtime_rs.h>
#endif
