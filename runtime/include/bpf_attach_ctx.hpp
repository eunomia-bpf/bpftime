#ifndef _BPF_ATTACH_CTX
#define _BPF_ATTACH_CTX

#include "attach_private_data.hpp"
#include "base_attach_impl.hpp"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "handler/prog_handler.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <mutex>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>


namespace bpftime
{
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
	// True while startup-recorded unmapped uprobes wait for a dlopen().
	bool has_pending_uprobes() const noexcept
	{
		return pending_uprobe_count.load(std::memory_order_acquire);
	}
	// Attach pending uprobes whose DSO is now mapped. Process-local:
	// never reads SHM or shm_lifecycle_lock; skips when ctx_mutex is busy.
	int attach_pending_uprobes();
	// Instantiate only bpf_prog_handler entries from global SHM without
	// attaching any uprobes or tracepoints (used by out-of-process perf
	// event sampling in the collector).
	int instantiate_progs_from_handlers(const runtime_config &config);
	// Register an attach implementation. Attach manager will take its
	// ownership. The third argument is a function that initializes a
	// corresponding attach private data with the given string.
	void register_attach_impl(
		std::initializer_list<int> &&attach_types,
		std::unique_ptr<attach::base_attach_impl> &&impl,
		std::function<std::unique_ptr<attach::attach_private_data>(
			const std::string_view &, int &)>
			private_data_creator);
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
		if (auto itr = attach_impls.find(attach_type);
		    itr != attach_impls.end()) {
			return itr->second.first;
		} else {
			return {};
		}
	}
	bpftime_prog *find_instantiated_prog(int handler_id) const;

	// The GPU helper mailbox of this context (used by tests), or null.
	void *get_gpu_comm_shared_mem_ptr() const;

private:
	mutable std::mutex ctx_mutex;
	// Monotonic shm epoch_seq last seen. Used to detect session switch and
	// rebind GPU resources/maps accordingly.
	std::uint64_t last_epoch_seq_seen = 0;
	int destroy_instantiated_attach_link_unlocked(int link_id);
	int destroy_all_attach_links_unlocked();
	void reset_instantiated_state_unlocked();

	// Opaque per-process GPU attach state (mailbox and watcher thread)
	// owned by the GPU attach backend under attach/nv_attach_impl.
	void *gpu_attach_state = nullptr;

	// Helpers provided by attach impls
	std::map<int, bpftime_helper_info> helpers;

	// handler_id -> instantiated programs
	std::map<int, std::unique_ptr<bpftime_prog>> instantiated_progs;
	// handler_id -> (instantiated attaches id, attach_impl*)
	std::map<int, std::pair<int, attach::base_attach_impl *>>
		instantiated_attach_links;
	// handler_id -> instantiated attach private data & attach type
	std::map<int,
		 std::pair<std::unique_ptr<attach::attach_private_data>, int>>
		instantiated_perf_events;
	// attach_type -> attach impl
	std::map<int, std::pair<attach::base_attach_impl *,
				std::function<std::unique_ptr<
					attach::attach_private_data>(
					const std::string_view &, int &)>>>
		attach_impls;
	// Holds the ownership of all attach impls
	std::vector<std::unique_ptr<attach::base_attach_impl>>
		attach_impl_holders;
	bool is_handler_instantiated(int id) const noexcept
	{
		return instantiated_progs.contains(id) ||
		       instantiated_attach_links.contains(id) ||
		       instantiated_perf_events.contains(id);
	}
	// Startup-pending unmapped uprobes: flat preallocated storage, no
	// heap or runtime allocation. The separate path pool keeps strings
	// stationary while the entry array compacts in place.
	static constexpr std::size_t max_pending_uprobes = 128;
	static constexpr std::size_t pending_module_name_max = 4096;
	static constexpr std::size_t pending_module_paths_capacity = 16384;
	struct pending_uprobe_link {
		int link_id;
		int target_id;
		int prog_id;
		int attach_type;
		uint32_t module_name_off;
		bool has_attach_cookie;
		uint64_t attach_cookie;
		uint64_t offset;
	};
	// Only [0, pending_uprobe_count) entries and [0, path_len) bytes are valid.
	pending_uprobe_link pending_uprobes[max_pending_uprobes];
	char pending_module_paths[pending_module_paths_capacity];
	std::size_t pending_module_paths_len = 0;
	std::atomic<std::size_t> pending_uprobe_count{ 0 };

	// Record an -ENOENT uprobe link encountered by the startup scan.
	void record_pending_uprobe(int id, int target_id,
				   const bpf_link_handler &link,
				   const handler_manager *manager);

	int instantiate_handler_at(const handler_manager *manager, int id,
				   int depth, const runtime_config &config,
				   bool handle_nv_attach_impl);
	int instantiate_prog_handler_at(int id, const bpf_prog_handler &handler,
					const runtime_config &config);
	int instantiate_bpf_link_handler_at(int id,
					    const bpf_link_handler &handler,
					    bool handle_nv_attach_impl);
	int instantiate_uprobe_perf_event(int id, int attach_type,
					  const char *module_name,
					  uint64_t offset);
	int instantiate_perf_event_handler_at(
		int id, const bpf_perf_event_handler &perf_handler,
		const handler_manager *manager);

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

    private:
	std::unordered_map<int, std::unique_ptr<bpftime_prog>> progs;
	std::unordered_map<int, std::unique_ptr<bpftime_prog>> *prev = nullptr;
};

} // namespace bpftime

#endif
