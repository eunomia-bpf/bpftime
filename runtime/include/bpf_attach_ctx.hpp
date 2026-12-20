#ifndef _BPF_ATTACH_CTX
#define _BPF_ATTACH_CTX

#include "base_attach_impl.hpp"
#include "bpftime_attach_ops.h"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "handler/link_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "handler/prog_handler.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <map>
#include <memory>
#include <optional>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <type_traits>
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
	using Impl = attach::base_attach_impl;
	using PrivateData = std::unique_ptr<attach::attach_private_data>;
	using private_data_factory =
		std::function<PrivateData(const std::string_view &, int &)>;
	struct Backend {
		bpftime_attach_ops ops{};
		void *self = nullptr;
		// Present only for legacy C++ registrations.
		std::unique_ptr<Impl> impl;
		private_data_factory factory;
	};
	struct Event {
		std::unique_ptr<void, void (*)(void *)> data;
		Backend *backend;
		int type;
	};
	struct Link {
		int id = 0;
		Backend *backend = nullptr;
		bpftime_prog *prog = nullptr;
		std::optional<uint64_t> cookie;
		static int run(void *, void *, size_t, uint64_t *) noexcept;
		static int run_signal(void *, void *, size_t, uint64_t *) noexcept;
	};
	using Links = std::map<int, Link>;

    public:
	bpf_attach_ctx();
	~bpf_attach_ctx();

	// Try every live handler. A failed handler does not abort the scan.
	// Warn once and report distinct unresolved failures after all passes.
	// On a missing manager return -1 and leave failed_count at zero.
	int init_attach_ctx_from_handlers(const handler_manager *manager,
					  const runtime_config &config,
					  int *failed_count = nullptr);
	// Same, using the handler manager of the global shared memory.
	int init_attach_ctx_from_handlers(const runtime_config &config,
					  int *failed_count = nullptr);
	// Attach link handlers that are not yet instantiated without resetting
	// active links. Non-blocking; skips when ctx_mutex or SHM epoch is
	// busy.
	int attach_uninstantiated_handlers(const runtime_config &config);
	// Instantiate only bpf_prog_handler entries from global SHM without
	// attaching any uprobes or tracepoints (used by out-of-process perf
	// event sampling in the collector).
	int instantiate_progs_from_handlers(const runtime_config &config);
	// Take ownership of the backend and its private data factory.
	int register_attach_impl(std::initializer_list<int> &&attach_types,
				 std::unique_ptr<Impl> &&impl,
				 private_data_factory private_data_creator);
	int destroy_instantiated_attach_link(int link_id);
	int destroy_all_attach_links();
	// Clear all instantiated state (programs/perf events/link bookkeeping).
	// Attach implementations stay registered, so the context can be reused
	// for a new tracing session without destroying the whole object.
	void reset_instantiated_state()
	{
		(void)destroy_all();
	}
	std::optional<Impl *> get_attach_impl_by_attach_type(int type);
	int register_ops(std::span<const int> types,
			 const bpftime_attach_ops &ops, void *self) noexcept;
	static std::optional<uint64_t> current_cookie() noexcept
	{
		auto *link = current_link();
		return link ? link->cookie : std::nullopt;
	}
	static int generate_stack(attach::stack_walk_data &walk) noexcept;
	int destroy_all();
	bpftime_prog *find_instantiated_prog(int handler_id) const;

	// The GPU helper mailbox of this context (used by tests), or null.
	void *get_gpu_comm_shared_mem_ptr() const;

    private:
	std::mutex ctx_mutex;
	// Monotonic shm epoch_seq last seen. Used to detect session switch and
	// rebind GPU resources/maps accordingly.
	std::uint64_t last_epoch_seq_seen = 0;
	int detach(Links::iterator link);
	int destroy_all_attach_links_unlocked();
	int reset_instantiated_state_unlocked();

	// Opaque per-process GPU attach state (mailbox and watcher thread)
	// owned by the GPU attach backend under attach/nv_attach_impl.
	void *gpu_attach_state = nullptr;

	// Backend owners must outlive links, events and programs.
	AttachRegistry registry{};
	std::array<Backend, std::extent_v<decltype(AttachRegistry::types)>>
		backends;
	size_t backend_count = 0;
	int add_backend(std::span<const int> types, Backend backend) noexcept;
	Backend *backend_for(int type);
	static const Link *current_link() noexcept
	{
		return static_cast<const Link *>(bpftime_rs_current_link());
	}

	// Link addresses remain stable until the source revokes callback entry.
	std::map<int, std::unique_ptr<bpftime_prog>> programs;
	std::map<int, Event> events;
	Links links;

	bool instantiated(int id) const noexcept
	{
		return programs.contains(id) || links.contains(id) ||
		       events.contains(id);
	}

	int instantiate(const handler_manager *manager, int id, int depth,
			const runtime_config &config, bool gpu_pass);
	int load_program(int id, const bpf_prog_handler &handler,
			 const runtime_config &config);
	int attach_link(int id, const bpf_link_handler &handler, bool gpu_pass);
	int prepare_event(int id, const bpf_perf_event_handler &event,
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
