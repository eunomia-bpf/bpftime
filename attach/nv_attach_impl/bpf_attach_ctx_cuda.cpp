#include "bpf_map/nv_gpu_array_map.hpp"
// SPDX-License-Identifier: MIT
//
// Copyright (c) 2022, eunomia-bpf org
// All rights reserved.
//
// CUDA attach backend: per-process helper mailbox, watcher thread, shm
// segment device registration and the glue filling nv_attach_private_data.
// It supplies the strong definitions of the weak hooks declared in
// bpftime_gpu_hooks.hpp, so runtime/ stays free of CUDA source.
#include "bpftime_runtime_rs.h"
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "cuda_helper_abi.hpp"
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "nv_attach_impl.hpp"
#include "nv_attach_private_data.hpp"
#include <bpf_attach_ctx.hpp>
#include <bpftime_gpu_hooks.hpp>
#include <atomic>
#include <cstdlib>
#include <memory>
#include <optional>
#include <spdlog/spdlog.h>
#include <thread>
#include <unistd.h>
#include "cuda.h"

namespace bpftime
{

// Device descriptor builder for the CUDA link, defined in gpu_map_ops.cpp.
void nv_create_map_basic_info(
	int filled_size, std::vector<attach::MapBasicInfo> *out);

namespace
{
// One attach context exists per process, so a single watcher thread and a
// single registered segment base are sufficient.
std::atomic<bool> g_cuda_watcher_atexit_registered{ false };
std::atomic<bool> g_cuda_watcher_stop{ false };
std::thread g_cuda_watcher_thread;
std::atomic<bool> g_shm_host_registered{ false };
std::atomic<uintptr_t> g_shm_device_base{ 0 };

void stop_cuda_watcher_thread_at_exit()
{
	g_cuda_watcher_stop.store(true, std::memory_order_release);
	if (g_cuda_watcher_thread.joinable()) {
		if (g_cuda_watcher_thread.get_id() ==
		    std::this_thread::get_id())
			g_cuda_watcher_thread.detach();
		else
			g_cuda_watcher_thread.join();
	}
}
} // namespace

// The remaining entry points are the strong definitions of the runtime's weak
// GPU hooks; they are the implementations themselves, not forwarding wrappers.
extern "C" {

void bpftime_gpu_start_watcher(void *state)
{
	auto *ctx = static_cast<cuda::CUDAContext *>(state);
	if (g_cuda_watcher_thread.joinable())
		return;
	auto flag = ctx->cuda_watcher_should_stop;
	g_cuda_watcher_stop.store(false, std::memory_order_release);
	g_cuda_watcher_thread = std::thread([flag, ctx]() {
		while (!flag->load(std::memory_order_acquire) &&
		       !g_cuda_watcher_stop.load(std::memory_order_acquire)) {
			if (ctx != nullptr &&
			    ctx->cuda_shared_mem->flag1 == 1) {
				std::atomic_thread_fence(
					std::memory_order_acquire);
				ctx->cuda_shared_mem->flag1 = 0;
				auto req_id = ctx->cuda_shared_mem->request_id;

				auto map_ptr = ctx->cuda_shared_mem->map_id;
				auto map_fd = map_ptr;
				SPDLOG_DEBUG(
					"CUDA Received call request id {}, map_ptr = {}, map_fd = {}",
					req_id, map_ptr, map_fd);
				if (req_id ==
				    (int)cuda::HelperOperation::MAP_LOOKUP) {
					const auto &req =
						ctx->cuda_shared_mem->req
							.map_lookup;
					auto &resp = ctx->cuda_shared_mem->resp
							     .map_lookup;
					auto ptr =
					bpftime_map_lookup_elem_with_origin(
						map_fd, req.key, false);
					resp.value = 0;
					if (ptr) {
						const auto host_ptr =
							reinterpret_cast<
								uintptr_t>(ptr);
						CUmemorytype mem_type =
							CU_MEMORYTYPE_HOST;
						bool is_device_ptr = false;
						if (cuPointerGetAttribute(
							    &mem_type,
							    CU_POINTER_ATTRIBUTE_MEMORY_TYPE,
							    (CUdeviceptr)host_ptr) ==
						    CUDA_SUCCESS) {
							is_device_ptr =
								(mem_type ==
								 CU_MEMORYTYPE_DEVICE) ||
								(mem_type ==
								 CU_MEMORYTYPE_UNIFIED);
						}

						if (is_device_ptr) {
							// GPU maps can return a CUDA device pointer directly.
							resp.value = host_ptr;
						} else {
							// Host-side lookups return pointers into the
							// shared-memory segment. Translate them with this
							// process's segment base so the resulting device
							// pointer is valid in this process only.
							const auto seg_host_base =
								ctx->shm_host_base;
							const auto seg_device_base =
								ctx->shm_device_base;
							const bool in_segment =
								seg_device_base != 0 &&
								host_ptr >= seg_host_base &&
								host_ptr <
									seg_host_base +
										ctx->shm_size;
							if (in_segment) {
								const auto offset =
									static_cast<
										intptr_t>(
										host_ptr) -
									static_cast<
										intptr_t>(
										seg_host_base);
								resp.value =
									static_cast<uintptr_t>(
										static_cast<intptr_t>(
											seg_device_base) +
										offset);
							} else {
								// A host pointer outside the registered
								// segment cannot be dereferenced by the
								// device; fail explicitly instead of
								// handing a bogus address to the kernel.
								SPDLOG_WARN(
									"CUDA: map lookup returned pointer {:x} outside the shm segment",
									host_ptr);
								resp.value = 0;
							}
						}
					}
					SPDLOG_DEBUG(
						"CUDA: Executing map lookup for {}, key= {:x} result = {:x}",
						map_fd,
						*(uintptr_t *)(uintptr_t)&req
							 .key,
						(uintptr_t)resp.value);

				} else if (req_id ==
					   (int)cuda::HelperOperation::
						   MAP_UPDATE) {
					const auto &req =
						ctx->cuda_shared_mem->req
							.map_update;
					auto &resp = ctx->cuda_shared_mem->resp
							     .map_update;
					resp.result =
					bpftime_map_update_elem_with_origin(
						map_fd, req.key, req.value,
						req.flags, false);
					SPDLOG_DEBUG(
						"CUDA: Executing map update for {}, result = {}",
						map_fd, resp.result);
				} else if (req_id ==
					   (int)cuda::HelperOperation::
						   MAP_DELETE) {
					const auto &req =
						ctx->cuda_shared_mem->req
							.map_delete;
					auto &resp = ctx->cuda_shared_mem->resp
							     .map_delete;

					resp.result =
					bpftime_map_delete_elem_with_origin(
						map_fd, req.key, false);
					SPDLOG_DEBUG(
						"CUDA: Executing map delete for {}, result = {}",
						map_fd, resp.result);
				} else if (req_id ==
					   (int)cuda::HelperOperation::
						   TRACE_PRINTK) {
					const auto &req =
						ctx->cuda_shared_mem->req
							.trace_printk;
					auto &resp = ctx->cuda_shared_mem->resp
							     .trace_printk;

					resp.result = bpftime_trace_printk(
						(uintptr_t)req.fmt,
						req.fmt_size, req.arg1,
						req.arg2, req.arg3);
					SPDLOG_DEBUG(
						"CUDA: Executing bpf_printk: {}, arg1={}, arg2={}, arg3={}",
						req.fmt, req.arg1, req.arg2,
						req.arg3);
				} else if (req_id ==
					   (int)cuda::HelperOperation::
						   GET_CURRENT_PID_TGID) {
					auto &resp = ctx->cuda_shared_mem->resp
							     .get_tid_pgid;
					static int tgid = getpid();
					static thread_local int tid = -1;
					if (tid == -1) {
						tid = gettid();
					}
					SPDLOG_DEBUG(
						"Called get_current_pid_tgid: pid={}, tgid={}",
						tid, tgid);
					resp.result =
						(((uint64_t)tgid) << 32) | tid;
				} else if (req_id ==
					   (int)cuda::HelperOperation::PUTS) {
					const auto &req =
						ctx->cuda_shared_mem->req.puts;
					auto &resp =
						ctx->cuda_shared_mem->resp.puts;
					SPDLOG_INFO("eBPF: {}", req.data);
					resp.result = 0;
				}

				else {
					SPDLOG_WARN("Unknown request id {}",
						    req_id);
				}

				// Make sure response writes are visible before signaling completion.
				std::atomic_thread_fence(
					std::memory_order_seq_cst);
				ctx->cuda_shared_mem->flag2 = 1;
				std::atomic_thread_fence(
					std::memory_order_seq_cst);
			}
			std::this_thread::sleep_for(
				std::chrono::milliseconds(1));
		}
		SPDLOG_INFO("Exiting CUDA watcher thread");
	});

	if (!g_cuda_watcher_atexit_registered.exchange(
		    true, std::memory_order_acq_rel))
		std::atexit(stop_cuda_watcher_thread_at_exit);
}

void *bpftime_gpu_create_attach_state()
{
	SPDLOG_INFO("Initializing per-process CUDA communication memory");
	auto cuda_ctx = cuda::create_cuda_context();
	if (!cuda_ctx || (*cuda_ctx)->cuda_shared_mem == nullptr)
		return nullptr;
	SPDLOG_INFO("CUDA context created");
	return cuda_ctx->release();
}

void bpftime_gpu_destroy_attach_state(void *state)
{
	delete static_cast<cuda::CUDAContext *>(state);
}

static std::atomic<uintptr_t> g_shm_host_base{ 0 };
static std::atomic<size_t> g_shm_size{ 0 };

bool bpftime_gpu_register_host_memory(void)
{
	if (g_shm_host_registered.load(std::memory_order_acquire))
		return true;
	size_t size = 0;
	void *base = bpftime_state_mapping(&size);
	if (!base)
		return false;
	const auto prefault_range = [](void *addr, std::size_t range_size) {
		constexpr std::size_t kPageSize = 4096;
		volatile unsigned char sink = 0;
		auto *p = static_cast<volatile unsigned char *>(addr);
		for (std::size_t i = 0; i < range_size; i += kPageSize) {
			sink = static_cast<unsigned char>(sink ^ p[i]);
		}
	};

	// Ensure we can map host memory into device address space
	cudaError_t flag_err = cudaSetDeviceFlags(cudaDeviceMapHost);
	if (flag_err != cudaSuccess &&
	    flag_err != cudaErrorSetOnActiveProcess) {
		SPDLOG_WARN("cudaSetDeviceFlags(cudaDeviceMapHost) failed: {}",
			    cudaGetErrorString(flag_err));
	}
	if (flag_err == cudaErrorSetOnActiveProcess) {
		// Clear the sticky error
		cudaGetLastError();
	}

	prefault_range(base, size);

	cudaError_t err = cudaHostRegister(
		base, size,
		cudaHostRegisterMapped | cudaHostRegisterPortable);
	if (err != cudaSuccess) {
		SPDLOG_ERROR("cudaHostRegister() failed: {}",
			     cudaGetErrorString(err));
		return false;
	}

	void *device_ptr = nullptr;
	err = cudaHostGetDevicePointer(&device_ptr, base, 0);
	if (err != cudaSuccess) {
		cudaGetLastError();
		SPDLOG_WARN(
			"cudaHostGetDevicePointer() for shm segment failed: {}",
			cudaGetErrorString(err));
	} else {
		g_shm_host_base.store(reinterpret_cast<uintptr_t>(base));
		g_shm_size.store(size);
		g_shm_device_base.store(reinterpret_cast<uintptr_t>(device_ptr),
					std::memory_order_release);
	}

	g_shm_host_registered.store(true, std::memory_order_release);
	SPDLOG_INFO("Registered shared memory with CUDA: addr={} size={}", base,
		    size);
	return true;
}

void bpftime_gpu_unregister_host_memory(void *base)
{
	if (!g_shm_host_registered.exchange(false, std::memory_order_acq_rel))
		return;
	g_shm_device_base.store(0, std::memory_order_release);
	g_shm_host_base.store(0);
	g_shm_size.store(0);
	cudaError_t err = cudaHostUnregister(base);
	if (err != cudaSuccess) {
		// Suppress noisy teardown errors which are benign during
		// shutdown.
		if (err == cudaErrorCudartUnloading ||
		    err == cudaErrorInvalidValue ||
		    err == cudaErrorInsufficientDriver) {
			return;
		}
		SPDLOG_WARN("cudaHostUnregister() failed: {}",
			    cudaGetErrorString(err));
		return;
	}
	SPDLOG_INFO("bpftime: Unregistered host memory from CUDA");
}

bool bpftime_gpu_is_nv_backend(void *impl)
{
	return impl && impl == attach::nv_attach_get_active_impl();
}
int bpftime_gpu_instantiate_link(void *state, void *data, void *impl,
				 const void *insns, size_t insn_cnt,
				 const char *prog_name, int attach_type,
				 int *attach_id_out)
{
	auto *ctx = static_cast<cuda::CUDAContext *>(state);
	auto *nv_data = dynamic_cast<attach::nv_attach_private_data *>(
		static_cast<attach::attach_private_data *>(data));
	if (!nv_data)
		return -EINVAL;
	nv_data->program_name = prog_name;
	nv_data->comm_shared_mem = ctx->cuda_shared_mem_device_pointer;
	nv_data->instructions.assign(
		static_cast<const ebpf_inst *>(insns),
		static_cast<const ebpf_inst *>(insns) + insn_cnt);
	SPDLOG_INFO(
		"Loaded {} instructions (original) for cuda ebpf program",
		insn_cnt);
	// Match map_info[1024] in the device trampoline's constant memory.
	nv_create_map_basic_info(1024, &nv_data->map_basic_info);
	*attach_id_out =
		static_cast<attach::base_attach_impl *>(impl)
			->create_attach_with_ebpf_callback(
				[](void *, size_t, uint64_t *) -> int {
					return 0;
				},
				*nv_data, attach_type);
	return 0;
}

} // extern "C"

// Hooks with no standalone implementation function: the stop/teardown entry
// points and the mailbox accessor over the opaque per-process state.
extern "C" {
void bpftime_gpu_stop_watcher(void *state)
{
	auto *ctx = static_cast<cuda::CUDAContext *>(state);
	if (ctx && ctx->cuda_watcher_should_stop)
		ctx->cuda_watcher_should_stop->store(true,
						      std::memory_order_release);
	stop_cuda_watcher_thread_at_exit();
}
void *bpftime_gpu_comm_shared_mem(void *state)
{
	return static_cast<cuda::CUDAContext *>(state)->cuda_shared_mem;
}
void bpftime_gpu_before_shm_unmap(void)
{
	stop_cuda_watcher_thread_at_exit();
	bpftime::nv_gpu_device_array_map_impl::release_all_local_views();
}
} // extern "C"

namespace cuda
{
std::optional<std::unique_ptr<cuda::CUDAContext>> create_cuda_context()
{
	auto cuda_ctx = std::make_optional(
		std::make_unique<cuda::CUDAContext>());
	if ((*cuda_ctx)->cuda_shared_mem == nullptr)
		return std::nullopt;
	return cuda_ctx;
}

CUDAContext::~CUDAContext()
{
	SPDLOG_INFO("Destructing CUDAContext");
	if (cuda_shared_mem != nullptr) {
		cudaFreeHost(cuda_shared_mem);
		cuda_shared_mem = nullptr;
	}
}
CUDAContext::CUDAContext()
	: cuda_shared_mem(nullptr), cuda_shared_mem_device_pointer(0),
	  shm_host_base(0), shm_size(0), shm_device_base(0)
{
	// Allocate a mailbox that belongs to this process only. Unlike the
	// previous design, it must not live in the shared shm segment: two agent
	// processes would otherwise poll and answer the same requests, and the
	// response pointers (which are per-process virtual addresses) would be
	// handed to the wrong CUDA context.
	void *host_ptr = nullptr;
	cudaError_t err = cudaHostAlloc(&host_ptr, sizeof(cuda::CommSharedMem),
					cudaHostAllocMapped);
	if (err != cudaSuccess || host_ptr == nullptr) {
		SPDLOG_ERROR("cudaHostAlloc for CommSharedMem failed: {}",
			     cudaGetErrorString(err));
		return;
	}
	cuda_shared_mem = static_cast<cuda::CommSharedMem *>(host_ptr);
	memset(cuda_shared_mem, 0, sizeof(*cuda_shared_mem));

	void *device_ptr = nullptr;
	err = cudaHostGetDevicePointer(&device_ptr, host_ptr, 0);
	if (err != cudaSuccess) {
		SPDLOG_ERROR(
			"cudaHostGetDevicePointer failed for CommSharedMem: {}",
			cudaGetErrorString(err));
		cudaFreeHost(host_ptr);
		cuda_shared_mem = nullptr;
		return;
	}
	cuda_shared_mem_device_pointer =
		reinterpret_cast<uintptr_t>(device_ptr);
	// Record this process's view of the shm segment. Host pointers returned
	// by map lookups live inside it and must be rebased on shm_device_base.
	// A context can exist before the global segment does (unit tests keep
	// one at namespace scope). There is no segment to record then, and
	// reading it would dereference its null header.
	if (bpftime_global_shm_is_initialized() &&
	    bpftime_gpu_register_host_memory()) {
		shm_host_base = g_shm_host_base.load();
		shm_size = g_shm_size.load();
		shm_device_base =
			g_shm_device_base.load(std::memory_order_acquire);
	}
	if (shm_device_base == 0) {
		SPDLOG_WARN(
			"shm segment is not registered for the device; GPU map lookups may fail");
	}

	SPDLOG_INFO("CommSharedMem host {:p} mapped to device {:p}",
		    host_ptr, device_ptr);
}

} // namespace cuda
} // namespace bpftime
