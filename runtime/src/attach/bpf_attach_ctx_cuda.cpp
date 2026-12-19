#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "cuda_runtime_api.h"
#include "driver_types.h"
#include "nv_attach_impl.hpp"
#include <bpf_attach_ctx.hpp>
#include <memory>
#include <optional>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <spdlog/spdlog.h>
#include "cuda.h"

extern "C" {
extern uint64_t bpftime_trace_printk(uint64_t fmt, uint64_t fmt_size,
				     uint64_t p1, uint64_t p2, uint64_t p3);
}

#define NV_SAFE_CALL_NO_THROW(x, error_message)                                \
	do {                                                                   \
		CUresult result = x;                                           \
		if (result != CUDA_SUCCESS) {                                  \
			SPDLOG_ERROR("error: {} failed with error code {}",    \
				     #x, (int)result);                         \
		}                                                              \
	} while (0)

namespace bpftime
{
namespace
{
std::atomic<bool> g_cuda_watcher_atexit_registered{ false };
std::atomic<bool> g_cuda_watcher_stop{ false };
std::atomic<std::thread *> g_cuda_watcher_thread{ nullptr };

void stop_cuda_watcher_thread_at_exit()
{
	g_cuda_watcher_stop.store(true, std::memory_order_release);
	if (auto *t = g_cuda_watcher_thread.exchange(
		    nullptr, std::memory_order_acq_rel);
	    t != nullptr && t->joinable())
		t->join();
}
} // namespace

void stop_cuda_watcher_before_shm_unmap()
{
	stop_cuda_watcher_thread_at_exit();
}

std::optional<attach::nv_attach_impl *>
bpf_attach_ctx::find_nv_attach_impl() const
{
	for (const auto &entry : this->attach_impl_holders) {
		if (auto p =
			    dynamic_cast<attach::nv_attach_impl *>(entry.get());
		    p)
			return p;
	}
	return {};
}
void bpf_attach_ctx::start_cuda_watcher_thread()
{
	if (!cuda_ctx)
		return;
	if (cuda_watcher_thread.joinable())
		return;
	auto flag = cuda_ctx->cuda_watcher_should_stop;
	g_cuda_watcher_stop.store(false, std::memory_order_release);
	cuda_watcher_thread = std::thread([flag, this]() {
		auto *ctx = cuda_ctx.get();

		while (!flag->load(std::memory_order_acquire) &&
		       !g_cuda_watcher_stop.load(std::memory_order_acquire)) {
			if (ctx != nullptr && ctx->cuda_shared_mem->flag1 == 1) {
				std::atomic_thread_fence(
					std::memory_order_acquire);
				ctx->cuda_shared_mem->flag1 = 0;
				auto req_id = ctx->cuda_shared_mem->request_id;

				auto map_ptr = ctx->cuda_shared_mem->map_id;
				auto map_fd = map_ptr;
				SPDLOG_DEBUG(
					"CUDA Received call request id {}, map_ptr = {}, map_fd = {}",
					req_id, map_ptr, map_fd);
				auto start_time =
					std::chrono::high_resolution_clock::now();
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
								// device; fail explicitly instead of handing
								// a bogus address to the kernel.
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
					// GPU helper puts joins the same
					// lock-free trace pipe as every other
					// BPF print path; host stdio stays
					// untouched.
					resp.result = static_cast<int>(
						bpftime_trace_pipe_publish(
							req.data,
							std::strlen(req.data)));
				}

				else {
					SPDLOG_WARN("Unknown request id {}",
						    req_id);
				}

				// Make sure response writes are visible before signaling completion.
				std::atomic_thread_fence(std::memory_order_seq_cst);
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
	g_cuda_watcher_thread.store(&cuda_watcher_thread,
				    std::memory_order_release);
}

void bpf_attach_ctx::stop_cuda_watcher_thread()
{
	if (!cuda_ctx)
		return;
	auto flag = cuda_ctx->cuda_watcher_should_stop;
	if (flag)
		flag->store(true, std::memory_order_release);
	std::thread *expected = &cuda_watcher_thread;
	g_cuda_watcher_thread.compare_exchange_strong(
		expected, nullptr, std::memory_order_acq_rel);
	if (cuda_watcher_thread.joinable()) {
		// The watcher cannot join itself; detach so ~std::thread does
		// not terminate the process.
		if (cuda_watcher_thread.get_id() == std::this_thread::get_id())
			cuda_watcher_thread.detach();
		else
			cuda_watcher_thread.join();
	}
}

namespace cuda
{

void cuda_context_destroyer(CUcontext ptr)
{
	NV_SAFE_CALL_NO_THROW(cuCtxDestroy(ptr), "destroy cuda context");
}
void cuda_module_destroyer(CUmodule ptr)
{
	NV_SAFE_CALL_NO_THROW(cuModuleUnload(ptr), "Unload CUDA module");
}

std::optional<std::unique_ptr<cuda::CUDAContext>> create_cuda_context()
{
	SPDLOG_INFO("Initializing per-process CUDA communication memory");
	auto cuda_ctx = std::make_optional(
		std::make_unique<cuda::CUDAContext>());
	if ((*cuda_ctx)->cuda_shared_mem == nullptr) {
		return std::nullopt;
	}

	SPDLOG_INFO("CUDA context created");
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
	set_cuda_shared_mem_device_pointer(cuda_shared_mem_device_pointer);

	// Record this process's view of the shm segment. Host pointers returned
	// by map lookups live inside it and must be rebased on shm_device_base.
	// A context can exist before the global segment does (the get_stack
	// unit tests keep one at namespace scope). There is no segment to
	// record then, and reading it would dereference its null header.
	if (bpftime_global_shm_is_initialized()) {
		auto &shm = shm_holder.global_shared_memory;
		shm_host_base = shm.get_segment_base();
		shm_size = shm.get_segment_size();
		shm_device_base = shm.get_cuda_segment_device_base();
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
