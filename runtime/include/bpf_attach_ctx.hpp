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


namespace bpftime
{
class handler_manager;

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

// Factory building one attach impl's private data from a spec string.
using attach_private_data_creator =
	attach::attach_private_data *(*)(const std::string_view &spec,
					int &err);

// Bounds for the process-local attach context tables (match SHM handler ceiling).
constexpr std::size_t BPFTIME_MAX_ATTACH_IMPL_TYPES = 32;
constexpr std::size_t BPFTIME_MAX_HELPER_IDS = 1024;
constexpr std::size_t BPFTIME_MAX_INSTANTIATED_HANDLERS = MAX_MAX_FD_COUNT;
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
		if (const auto *slot = find_attach_impl_slot(attach_type))
			return slot->impl;
		return {};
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

	// Helpers provided by attach impls, indexed by helper id; fn==null is free.
	std::array<bpftime_helper_info, BPFTIME_MAX_HELPER_IDS> helper_table{};

	// handler_id (SHM slot) -> instantiated program
	std::array<std::unique_ptr<bpftime_prog>,
		   BPFTIME_MAX_INSTANTIATED_HANDLERS>
		prog_slots{};
	// handler_id -> (instantiated attach id, attach impl)
	struct attach_link_slot {
		int attach_id = -1;
		attach::base_attach_impl *impl = nullptr;
	};
	std::array<attach_link_slot, BPFTIME_MAX_INSTANTIATED_HANDLERS>
		attach_link_slots{};
	// handler_id -> instantiated attach private data & attach type
	struct perf_event_slot {
		std::unique_ptr<attach::attach_private_data> priv_data;
		int attach_type = -1;
	};
	std::array<perf_event_slot, BPFTIME_MAX_INSTANTIATED_HANDLERS>
		perf_event_slots{};
	// attach_type -> attach impl and its private-data factory
	struct attach_impl_slot {
		int attach_type = -1;
		attach::base_attach_impl *impl = nullptr;
		attach_private_data_creator creator = nullptr;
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
		if ((std::size_t)id >= BPFTIME_MAX_INSTANTIATED_HANDLERS)
			return false;
		return prog_slots[id] != nullptr ||
		       attach_link_slots[id].impl != nullptr ||
		       (bool)perf_event_slots[id].priv_data;
	}
	const attach_impl_slot *find_attach_impl_slot(int attach_type) const noexcept
	{
		for (const auto &slot : attach_impl_table) {
			if (slot.impl && slot.attach_type == attach_type)
				return &slot;
		}
		return nullptr;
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

	bpftime_prog *find(int handler_id) const noexcept;
	bpftime_prog *emplace(int handler_id,
			      std::unique_ptr<bpftime_prog> prog);

    private:
	struct entry {
		int handler_id = -1;
		std::unique_ptr<bpftime_prog> prog;
	};
	std::array<entry, BPFTIME_MAX_TEST_RUN_CACHE_ENTRIES> entries{};
	scoped_test_run_prog_cache *prev = nullptr;
};
} // namespace bpftime

#endif
