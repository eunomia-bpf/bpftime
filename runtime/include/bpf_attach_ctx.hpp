#ifndef _BPF_ATTACH_CTX
#define _BPF_ATTACH_CTX

#include "attach_private_data.hpp"
#include "base_attach_impl.hpp"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "handler/prog_handler.hpp"
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include "cuda.h"
#include "nv_attach_impl.hpp"
#endif

namespace bpftime
{

#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
namespace cuda
{
	// The old 1<<30 value makes the shared segment too large for Boost IPC.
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
} // namespace cuda
#endif

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
namespace cuda
{
// The device-side twin of this struct lives in
// attach/nv_attach_impl/trampoline/default_trampoline.cu, and the two must
// describe the same bytes: the host allocates and zeroes this one, the device
// reads and writes those bytes through the offsets it compiled from its own
// copy. `trampoline_ptx.h` is generated from the device copy, so a change to
// either size means regenerating it (make -C attach/nv_attach_impl/trampoline).
// The shipped `trampoline_ptx.h` bakes in the offsets of the fields it touches:
// `1048600` is `req.map_update.value` and `2097184` is `resp`. Pinning them
// here turns a silent layout skew into a build error on the host, which is
// where it can be fixed.
static_assert(offsetof(CommSharedMem, req) +
			      offsetof(HelperCallRequest, map_update) +
			      GPU_HELPER_MAX_BUF ==
		      1048600,
	      "CommSharedMem/req layout changed: regenerate trampoline_ptx.h");
static_assert(offsetof(CommSharedMem, resp) == 2097184,
	      "CommSharedMem/resp offset changed: regenerate trampoline_ptx.h");
struct CUDAContext {
	// Signals the watcher thread to stop. CUDAContext joins the thread in
	// its destructor, so the pointed-to atomic always outlives the thread.
	std::atomic<bool> cuda_watcher_should_stop{ false };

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

inline std::atomic<uintptr_t> &cuda_shared_mem_device_pointer_storage() noexcept
{
	static std::atomic<uintptr_t> value{ 0 };
	return value;
}

inline void set_cuda_shared_mem_device_pointer(uintptr_t ptr) noexcept
{
	cuda_shared_mem_device_pointer_storage().store(ptr,
						      std::memory_order_release);
}

inline uintptr_t get_cuda_shared_mem_device_pointer() noexcept
{
	return cuda_shared_mem_device_pointer_storage().load(
		std::memory_order_acquire);
}

} // namespace cuda
#endif



class handler_manager;
class bpftime_prog;

struct perf_sample_override {
	int pid = 0;
	int tid = 0;
	uint64_t fsbase = 0;
	uint64_t stack_rsp = 0;
	const uint8_t *stack_data = nullptr;
	size_t stack_len = 0;
	const char *comm = nullptr;
	uint64_t ktime_ns = 0;
	bool has_cookie = false;
	uint64_t attach_cookie = 0;
	uint64_t func_ip = 0;
};

extern thread_local const perf_sample_override *current_perf_sample_override;

using syscall_hooker_func_t = int64_t (*)(int64_t sys_nr, int64_t arg1,
					  int64_t arg2, int64_t arg3,
					  int64_t arg4, int64_t arg5,
					  int64_t arg6, int64_t user_ip,
					  int64_t user_sp, int64_t user_bp);

// Factory creating the attach-private data for one attach type. The returned
// object is owned by the attach context; nullptr with an error code means the
// spec could not be parsed.
using attach_private_data_creator =
	attach::attach_private_data *(*)(const std::string_view &spec,
					int &err);

// Fixed bounds for the process-local attach context tables. Handler-indexed
// tables use the same slot ceiling as the shared-memory handler manager.
constexpr std::size_t BPFTIME_MAX_ATTACH_IMPL_TYPES = 32;
constexpr std::size_t BPFTIME_MAX_HELPER_IDS = 1024;
constexpr std::size_t BPFTIME_MAX_INSTANTIATED_HANDLERS =
	DEFAULT_MAX_FD_COUNT;
constexpr std::size_t BPFTIME_MAX_TEST_RUN_CACHE_ENTRIES = 64;
class bpf_attach_ctx {
public:
	bpf_attach_ctx();
	~bpf_attach_ctx();

	// Create a bpf_attach_ctx from a handler manager, instantiating every
	// handler in it. Returns 0 once the scanned handlers are confirmed
	// stable, or -EAGAIN when the shm epoch kept moving. A handler that
	// fails to instantiate does not abort the other handlers: when the
	// scan is confirmed stable, the failures are reported as one
	// SPDLOG_WARN and the number of distinct handlers that still are not
	// instantiated at the end of the stable scan is written to
	// failed_count (when non-null). failed_count is set to zero on entry
	// and stays zero on a non-zero return, so it is meaningful only when
	// the call returns 0. The added parameter has a default argument, so
	// existing callers stay source-compatible and the class layout is
	// unchanged.
	int init_attach_ctx_from_handlers(const handler_manager *manager,
					  const runtime_config &config,
					  int *failed_count = nullptr);
	// Same, using the handler manager of the global shared memory.
	int init_attach_ctx_from_handlers(const runtime_config &config,
					  int *failed_count = nullptr);
	// Attach link handlers that are not yet instantiated without resetting
	// active links. Non-blocking; skips when ctx_mutex or SHM epoch is busy.
	int attach_uninstantiated_handlers(const runtime_config &config);
	// Instantiate only bpf_prog_handler entries from global SHM without
	// attaching any uprobes or tracepoints (used by out-of-process perf
	// event sampling in the collector).
	int instantiate_progs_from_handlers(const runtime_config &config);
	// Register an attach implementation. Attach manager will take its
	void register_attach_impl(const int *attach_types,
				  std::size_t attach_type_count,
				  std::unique_ptr<attach::base_attach_impl>
					  impl,
				  attach_private_data_creator private_data_creator);
	// Destroy a specific attach link
	int destroy_instantiated_attach_link(int link_id);
	// Destroy all instantiated attach links
	int destroy_all_attach_links();
	// Clear all instantiated state (programs/perf events/link bookkeeping).
	// Attach implementations stay registered, so the context can be reused
	// for a new tracing session without destroying the whole object.
	void reset_instantiated_state();
	std::optional<attach::base_attach_impl *>
	get_attach_impl_by_attach_type(int attach_type)
	{
		for (const auto &slot : attach_impl_table) {
			if (slot.used && slot.attach_type == attach_type)
				return slot.impl;
		}
		return {};
	}
	bpftime_prog *find_instantiated_prog(int handler_id) const;

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	std::optional<attach::nv_attach_impl *> find_nv_attach_impl() const;
	// The per-process CUDA mailbox owned by this context (used by tests)
	cuda::CommSharedMem *get_cuda_comm_shared_mem_ptr() const
	{
		return cuda_ctx ? cuda_ctx->cuda_shared_mem : nullptr;
	}
#endif

private:
	mutable std::mutex ctx_mutex;
	// Monotonic shm epoch_seq last seen. Used to detect session switch and
	// rebind GPU resources/maps accordingly.
	std::uint64_t last_epoch_seq_seen = 0;
	int destroy_instantiated_attach_link_unlocked(int link_id);
	int destroy_all_attach_links_unlocked();
	void reset_instantiated_state_unlocked();

#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	// Start host thread for handling map requests from CUDA
	void start_cuda_watcher_thread();
	void stop_cuda_watcher_thread();
	std::unique_ptr<cuda::CUDAContext> cuda_ctx;
	std::thread cuda_watcher_thread;
#endif
	// Helpers provided by attach impls, indexed by helper id.
	struct helper_slot {
		bpftime_helper_info info{};
		bool used = false;
	};
	std::array<helper_slot, BPFTIME_MAX_HELPER_IDS> helper_table{};

	// handler_id (SHM slot) -> instantiated program
	std::array<std::unique_ptr<bpftime_prog>,
		   BPFTIME_MAX_INSTANTIATED_HANDLERS>
		prog_slots{};
	// handler_id -> (instantiated attach id, attach impl)
	struct attach_link_slot {
		int attach_id = -1;
		attach::base_attach_impl *impl = nullptr;
		bool used = false;
	};
	std::array<attach_link_slot, BPFTIME_MAX_INSTANTIATED_HANDLERS>
		attach_link_slots{};
	// handler_id -> instantiated attach private data & attach type
	struct perf_event_slot {
		std::unique_ptr<attach::attach_private_data> priv_data;
		int attach_type = -1;
		bool used = false;
	};
	std::array<perf_event_slot, BPFTIME_MAX_INSTANTIATED_HANDLERS>
		perf_event_slots{};
	// attach_type -> attach impl and its private-data factory
	struct attach_impl_slot {
		int attach_type = -1;
		attach::base_attach_impl *impl = nullptr;
		attach_private_data_creator creator = nullptr;
		bool used = false;
	};
	std::array<attach_impl_slot, BPFTIME_MAX_ATTACH_IMPL_TYPES>
		attach_impl_table{};
	// Holds the ownership of all attach impls
	std::array<std::unique_ptr<attach::base_attach_impl>,
		   BPFTIME_MAX_ATTACH_IMPL_TYPES>
		attach_impl_holders{};
	std::size_t attach_impl_holder_count = 0;
	bool is_handler_instantiated(int id) const noexcept
	{
		if (id < 0 ||
		    (std::size_t)id >= BPFTIME_MAX_INSTANTIATED_HANDLERS)
			return false;
		return prog_slots[id] != nullptr ||
		       attach_link_slots[id].used ||
		       perf_event_slots[id].used;
	}

	int instantiate_handler_at(const handler_manager *manager, int id,
				   int depth, const runtime_config &config,
				   bool handle_nv_attach_impl);
	int instantiate_prog_handler_at(int id, const bpf_prog_handler &handler,
					const runtime_config &config);
	int instantiate_bpf_link_handler_at(int id,
					    const bpf_link_handler &handler,
					    bool handle_nv_attach_impl);
	int instantiate_perf_event_handler_at(
		int id, const bpf_perf_event_handler &perf_handler);

#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
	void create_map_basic_info(
		std::span<attach::MapBasicInfo> basic_info);
#endif
};

int load_prog_and_helpers(bpftime_prog *prog, const runtime_config &config);

// Call-scoped cache of JIT-compiled tail-call targets for BPF_PROG_TEST_RUN.
// Owned on the stack of BPF_PROG_TEST_RUN so targets are compiled once per
// test-run call and discarded on return (no stale fd reuse, no cross-thread
// state, and untouched on the agent hot path).
class scoped_test_run_prog_cache {
    public:
	scoped_test_run_prog_cache();
	~scoped_test_run_prog_cache();
	scoped_test_run_prog_cache(const scoped_test_run_prog_cache &) = delete;
	scoped_test_run_prog_cache &
	operator=(const scoped_test_run_prog_cache &) = delete;

	bpftime_prog *find(int handler_id) const noexcept;
	bpftime_prog *emplace(int handler_id,
			      std::unique_ptr<bpftime_prog> prog);

    private:
	struct entry {
		int handler_id = -1;
		std::unique_ptr<bpftime_prog> prog;
		bool used = false;
	};
	std::array<entry, BPFTIME_MAX_TEST_RUN_CACHE_ENTRIES> entries{};
	scoped_test_run_prog_cache *prev = nullptr;
};
} // namespace bpftime

#endif
