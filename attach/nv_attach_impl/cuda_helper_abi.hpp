// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// Host-side ABI of the GPU helper mailbox shared with the device trampoline
// (attach/nv_attach_impl/trampoline/default_trampoline.cu); same bytes.
#ifndef _CUDA_HELPER_ABI_HPP
#define _CUDA_HELPER_ABI_HPP
#include "cuda.h"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

namespace bpftime
{
namespace cuda
{
// The old 1<<30 value makes the shared segment too large for shared memory.
#ifndef BPFTIME_GPU_HELPER_MAX_BUF
// Upper bound for key/value staging buffers used by the GPU->host helper
// bridge. This is a layout-affecting constant: if you change it, you must
// also regenerate `attach/nv_attach_impl/trampoline_ptx.h`.
#define BPFTIME_GPU_HELPER_MAX_BUF (1 << 20)
#endif
static constexpr std::size_t GPU_HELPER_MAX_BUF = BPFTIME_GPU_HELPER_MAX_BUF;

enum class HelperOperation {
	MAP_LOOKUP = 1,
	MAP_UPDATE = 2,
	MAP_DELETE = 3,
	MAP_GET_NEXT_KEY = 4,
	TRACE_PRINTK = 6,
	GET_CURRENT_PID_TGID = 14,
	PUTS = 501
};

union HelperCallRequest {
	struct {
		char key[GPU_HELPER_MAX_BUF];
	} map_lookup;
	struct {
		char key[GPU_HELPER_MAX_BUF];
		char value[GPU_HELPER_MAX_BUF];
		uint64_t flags;
	} map_update;
	struct {
		char key[GPU_HELPER_MAX_BUF];
	} map_delete;

	struct {
		char fmt[1000];
		int fmt_size;
		unsigned long arg1, arg2, arg3;
	} trace_printk;
	struct {
		char data[10000];
	} puts;
	struct {
	} get_tid_pgid;
};

union HelperCallResponse {
	struct {
		int result;
	} map_update, map_delete, trace_printk, puts;
	struct {
		// Device-side address returned to the GPU helper, stored as an
		// integer rather than a host pointer inside cross-process SHM.
		uintptr_t value;
	} map_lookup;
	struct {
		uint64_t result;
	} get_tid_pgid;
};
struct CommSharedMem {
	volatile int flag1;
	volatile int flag2;
	int occupy_flag;
	volatile int request_id;
	volatile long map_id;
	HelperCallRequest req;
	HelperCallResponse resp;
	uint64_t time_sum[8];
};

// Device-side twin: attach/nv_attach_impl/trampoline/default_trampoline.cu.
// The generated trampoline_ptx.h bakes in these offsets, so pinning them
// turns a silent layout skew into a host build error; regenerate the PTX
// (make -C attach/nv_attach_impl/trampoline) if either size changes.
static_assert(offsetof(CommSharedMem, req) +
			      offsetof(HelperCallRequest, map_update) +
			      GPU_HELPER_MAX_BUF ==
		      1048600,
	      "CommSharedMem/req layout changed: regenerate trampoline_ptx.h");
static_assert(offsetof(CommSharedMem, resp) == 2097184,
	      "CommSharedMem/resp offset changed: regenerate trampoline_ptx.h");

struct CUDAContext {
	// Indicate whether cuda watcher thread should stop
	std::shared_ptr<std::atomic<bool>> cuda_watcher_should_stop =
		std::make_shared<std::atomic<bool>>(false);

	// Per-process mailbox in pinned host memory. Every agent owns its own
	// copy, so concurrent agents cannot steal or overwrite each other's
	// helper requests.
	cuda::CommSharedMem *cuda_shared_mem;
	// Device-visible pointer of the private mailbox
	uintptr_t cuda_shared_mem_device_pointer;
	// Base address and size of the shm segment in this process. Values
	// returned by host-side map lookups live inside this segment, so device
	// pointers must be derived from the segment base.
	uintptr_t shm_host_base;
	std::size_t shm_size;
	// Device-visible base address of the registered shm segment
	uintptr_t shm_device_base;

	CUDAContext();

	// Owns a cudaFreeHost-managed raw pointer, so a defaulted move would
	// copy it and free the mailbox twice. Instances are only held behind
	// std::unique_ptr and are never moved.
	CUDAContext(CUDAContext &&) = delete;
	CUDAContext &operator=(CUDAContext &&) = delete;
	CUDAContext(const CUDAContext &) = delete;
	CUDAContext &operator=(const CUDAContext &) = delete;

	virtual ~CUDAContext();
};

std::optional<std::unique_ptr<cuda::CUDAContext>> create_cuda_context();

} // namespace cuda
} // namespace bpftime
#endif
