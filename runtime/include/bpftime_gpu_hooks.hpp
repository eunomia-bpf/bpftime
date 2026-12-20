// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// Direct linker boundary between the runtime and the NVIDIA GPU attach
// backend under attach/nv_attach_impl. The runtime defines weak fallback
// symbols for every hook, so a CPU-only process links without the backend and
// sees null/no-op results; the backend supplies the strong definitions, which
// the static linker selects when both are linked (the backend is pulled in
// whole-archive under BPFTIME_ENABLE_CUDA_ATTACH). A weak definition is
// honoured by both ELF and Mach-O, so no callback table, registry struct or
// runtime registration constructor crosses this layer. The interface is plain
// C linkage with scalar and opaque-pointer arguments only.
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
// True when the private data is the CUDA attach backend's own type.
bool bpftime_gpu_is_nv_attach_private_data(void *data);
int bpftime_gpu_instantiate_link(void *state, void *data, void *impl,
				 const void *insns, size_t insn_cnt,
				 const char *prog_name, int verifier_mode,
				 int attach_type, int *attach_id_out);

// Shared-memory segment registration for device access.
bool bpftime_gpu_register_host_memory(void *base, size_t size);
void bpftime_gpu_unregister_host_memory(void *base);
void bpftime_gpu_before_shm_unmap(void);

// GPU ringbuf draining.
int bpftime_gpu_poll_ringbuf(int mapfd, void *cb_ctx,
			     void (*cb)(const void *, uint64_t, void *));

// GPU map lifecycle and per-key operations. The runtime reaches these only for
// the seven GPU map types; their implementations and shared-memory storage
// live entirely in the attach backend.
int bpftime_gpu_map_alloc(int id, const char *name,
			  const bpftime::bpf_map_attr *attr);
void bpftime_gpu_map_free(int id);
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
