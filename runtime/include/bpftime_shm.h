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
int bpftime_register_map_ops(int map_type, bpftime_map_ops *ops);
} // namespace bpftime
using bpftime_map_attr = bpftime::bpf_map_attr;
using bpftime_shm_open_type = bpftime::shm_open_type;
using bpftime_map_type_id = bpftime::bpf_map_type;
extern "C" {
#else
int bpftime_register_map_ops(int map_type, struct bpftime_map_ops *ops);
typedef struct bpf_map_attr bpftime_map_attr;
typedef enum shm_open_type bpftime_shm_open_type;
typedef int bpftime_map_type_id;
#endif

// On failure bpftime_global_shm_is_initialized() stays false.
void bpftime_initialize_global_shm(bpftime_shm_open_type type);
// Destroy unmaps the local segment. Only remove unlinks the shared name.
void bpftime_destroy_global_shm(void);
void bpftime_remove_global_shm(void);
// The process-local flag remains readable after unmapping during teardown.
bool bpftime_global_shm_is_initialized(void);

// Kernel BPF_PERF_EVENT attach type on all supported platforms.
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
int bpftime_link_create(int fd, struct bpf_link_create_args *args);
int bpftime_progs_create(int fd, const struct ebpf_inst *insn, size_t insn_cnt,
			 const char *prog_name, int prog_type);
int bpftime_maps_create(int fd, const char *name, bpftime_map_attr attr);
int bpftime_maps_dup(int oldfd, int newfd);
int bpftime_map_get_info(int fd, bpftime_map_attr *out_attr,
			 const char **out_name, bpftime_map_type_id *type);

void *bpftime_get_array_map_raw_data(int fd);
int bpftime_shared_perf_event_output(int fd, const void *buf, size_t size);
uint32_t bpftime_map_value_size_from_syscall(int fd);

// Lookup returns a borrowed value or NULL. Mutations and iteration return
// zero or a negative error. Legacy backends may return -1 and set errno.
int bpftime_map_get_next_key(int fd, const void *key, void *next_key);
const void *bpftime_map_lookup_elem(int fd, const void *key);
long bpftime_map_update_elem(int fd, const void *key, const void *value,
			     uint64_t flags);
long bpftime_map_delete_elem(int fd, const void *key);
// Keyed for hash maps, keyless pop for queue and stack maps.
long bpftime_map_lookup_and_delete_elem(int fd, const void *key, void *value);

// Probe and tracepoint creation also accept -1 to allocate a new fd.
int bpftime_uprobe_create(int fd, int pid, const char *name, uint64_t offset,
			  bool retprobe, size_t ref_ctr_off);
#ifdef BPFTIME_ENABLE_ROCM_ATTACH
int bpftime_rocm_attach_create(int fd, const char *func_name, bool retprobe);
#endif
int bpftime_kprobe_create(int fd, const char *func_name, uint64_t addr,
			  bool retprobe, size_t ref_ctr_off);
int bpftime_tracepoint_create(int fd, int pid, int32_t tp_id);

int bpftime_perf_event_enable(int fd);
int bpftime_perf_event_disable(int fd);
int bpftime_attach_perf_to_bpf(int perf_fd, int bpf_fd);

void bpftime_close(int fd);
int bpftime_add_custom_perf_event(int type, const char *attach_argument);

#ifdef __cplusplus
}
#endif
#endif
