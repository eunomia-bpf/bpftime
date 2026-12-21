#ifndef _BPF_ATTACH_CTX
#define _BPF_ATTACH_CTX

#include "base_attach_impl.hpp"
#include "bpftime_attach_ops.h"
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <mutex>
#include <span>
#include <string_view>
#include <unordered_map>
#include <type_traits>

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
	struct Link {
		Backend *backend;
		bpftime_prog *prog;
		std::optional<uint64_t> cookie;
		static int run(void *, void *, size_t, uint64_t *) noexcept;
		static int run_signal(void *, void *, size_t, uint64_t *) noexcept;
	};

    public:
	bpf_attach_ctx();
	~bpf_attach_ctx();

	// Report distinct failures after all passes. Missing manager returns -1.
	int init_attach_ctx_from_handlers(const handler_manager *manager,
					  const runtime_config &config,
					  int *failed_count = nullptr);
	int init_attach_ctx_from_handlers(const runtime_config &config,
					  int *failed_count = nullptr);
	// Loader refresh skips a busy context or session switch.
	int attach_uninstantiated_handlers(const runtime_config &config);
	// Load programs without arming hooks for out-of-process sampling.
	int instantiate_progs_from_handlers(const runtime_config &config);
	int register_attach_impl(std::initializer_list<int> &&attach_types,
				 std::unique_ptr<Impl> &&impl,
				 private_data_factory private_data_creator);
	int destroy_instantiated_attach_link(int link_id);
	int destroy_all_attach_links();
	// Keep registrations across sessions.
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

	void *get_gpu_comm_shared_mem_ptr() const;

    private:
	std::mutex ctx_mutex;
	uint64_t epoch = 0;
	std::unique_ptr<AttachSlot[]> slots;
	size_t capacity = 0;
	struct Pass;
	int run(AttachKind, const runtime_config * = nullptr,
		const handler_manager * = nullptr, int fd = -1);

	void *gpu_attach_state = nullptr;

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
