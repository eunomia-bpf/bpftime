// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// CPU builds use weak defaults for GPU map operations and teardown.
#ifndef _BPFTIME_GPU_HOOKS_HPP
#define _BPFTIME_GPU_HOOKS_HPP
#include <cstddef>
#include <cstdint>
namespace bpftime
{
struct bpf_map_attr;
} // namespace bpftime
extern "C" {
// Per-process GPU attach state (helper mailbox and watcher thread).
void *bpftime_gpu_create_attach_state(void);
void bpftime_gpu_destroy_attach_state(void *state);
void bpftime_gpu_start_watcher(void *state);
void bpftime_gpu_stop_watcher(void *state);
void *bpftime_gpu_comm_shared_mem(void *state);
// Other backends can register the same numeric probe types.
bool bpftime_gpu_is_nv_backend(void *impl);
int bpftime_gpu_instantiate_link(void *state, void *data, void *impl,
				 const void *insns, size_t insn_cnt,
				 const char *prog_name, int attach_type,
				 int *attach_id_out);

// Shared-memory segment registration for device access.
bool bpftime_gpu_register_host_memory(void);
void bpftime_gpu_unregister_host_memory(void *base);
void bpftime_gpu_before_shm_unmap(void);

// GPU ringbuf draining.
int bpftime_gpu_poll_ringbuf(int mapfd, void *cb_ctx,
			     void (*cb)(const void *, uint64_t, void *));

// GPU operations resolve the payload in the runtime's shared map slab.
// Creation reserves the payload synchronously before the fd is published.
// Destruction receives the payload after the last reference is released.
int bpftime_gpu_map_create(int id, const bpftime::bpf_map_attr *attr,
			   void *reserve_ctx,
			   void *(*reserve_fn)(void *, size_t));
// Retire local imports on descriptor close, even with outstanding references.
void bpftime_gpu_map_close(void *data);
void bpftime_gpu_map_destroy(void *data);
void *bpftime_gpu_map_lookup(int id, const void *key, bool from_syscall);
long bpftime_gpu_map_update(int id, const void *key, const void *value,
			    uint64_t flags, bool from_syscall);
long bpftime_gpu_map_delete(int id, const void *key, bool from_syscall);
int bpftime_gpu_map_next_key(int id, const void *key, void *next_key,
			     bool from_syscall);
// Actual per-key thread count of a constructed map; 0 when not applicable.
uint64_t bpftime_gpu_map_thread_count(int id);
}
#endif
