// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// Neutral boundary between the runtime and the GPU attach backend under
// attach/nv_attach_impl. CPU-only builds leave every slot null; the CUDA
// backend fills the table once through a library constructor.
#ifndef _BPFTIME_GPU_HOOKS_HPP
#define _BPFTIME_GPU_HOOKS_HPP
#include "base_attach_impl.hpp"
#include <cstddef>
#include <cstdint>
struct ebpf_inst;
namespace bpftime
{
struct bpftime_gpu_attach_hooks {
	// Per-process GPU attach state (mailbox, watcher thread).
	void *(*create_attach_state)() = nullptr;
	void (*destroy_attach_state)(void *state) = nullptr;
	void (*start_watcher)(void *state) = nullptr;
	void (*stop_watcher)(void *state) = nullptr;
	void *(*comm_shared_mem)(void *state) = nullptr;
	// True when the private data is the CUDA attach backend's own type.
	bool (*is_nv_attach_private_data)(
		attach::attach_private_data *data) = nullptr;
	int (*instantiate_cuda_link)(
		void *state, attach::attach_private_data *data,
		attach::base_attach_impl *impl, const ebpf_inst *insns,
		size_t insn_cnt, const char *prog_name, int attach_type,
		int *attach_id_out) = nullptr;

	// Shared-memory segment registration for device access.
	bool (*register_host_memory)(void *base, size_t size) = nullptr;
	void (*unregister_host_memory)(void *base) = nullptr;
	void (*before_shm_unmap)() = nullptr;

	// GPU ringbuf draining.
	int (*poll_gpu_ringbuf)(int mapfd, void *cb_ctx,
				void (*cb)(const void *, uint64_t,
					   void *)) = nullptr;
};

const bpftime_gpu_attach_hooks &bpftime_get_gpu_attach_hooks();
void bpftime_set_gpu_attach_hooks(const bpftime_gpu_attach_hooks *hooks);
} // namespace bpftime
#endif
