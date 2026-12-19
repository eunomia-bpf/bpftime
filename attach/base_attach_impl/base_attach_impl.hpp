#ifndef _BPFTIME_BASE_ATTACH_IMPL_HPP
#define _BPFTIME_BASE_ATTACH_IMPL_HPP

#include "spdlog/spdlog.h"
#include <atomic>
#include <cstdint>
#include <cerrno>
#include <functional>
#include <optional>
#include <type_traits>
#include "attach_private_data.hpp"
namespace bpftime
{
// Compile-time noexcept gate for BPF helpers invoked across uBPF/LLVM JIT
// frames (which lack DWARF .eh_frame unwind info).
class bpftime_helper_fn {
	void *raw = nullptr;

    public:
	constexpr bpftime_helper_fn() noexcept = default;
	template <typename R, typename... Args>
	constexpr bpftime_helper_fn(R (*f)(Args...) noexcept) noexcept
		: raw(reinterpret_cast<void *>(f)) {}
	template <typename R, typename... Args>
	constexpr bpftime_helper_fn(R (*f)(Args..., ...) noexcept) noexcept
		: raw(reinterpret_cast<void *>(f)) {}
	constexpr operator void *() const noexcept { return raw; }
	constexpr bool
	operator==(const bpftime_helper_fn &) const noexcept = default;
};

namespace attach
{
struct MapBasicInfo {
	bool enabled;
	int key_size;
	int value_size;
	int max_entries;
	int map_type;
	void *extra_buffer;
	uint64_t max_thread_count;
};
struct override_return_set_callback {
	void (*fn)(void *, uint64_t, uint64_t) noexcept = nullptr;
	void *ctx = nullptr;

	constexpr bool has_value() const noexcept
	{
		return fn != nullptr;
	}
	constexpr explicit operator bool() const noexcept
	{
		return fn != nullptr;
	}
	constexpr void reset() noexcept
	{
		fn = nullptr;
		ctx = nullptr;
	}
	void operator()(uint64_t ctx_val, uint64_t value) const noexcept
	{
		fn(ctx, ctx_val, value);
	}
};
static_assert(std::is_trivially_destructible_v<override_return_set_callback>);

// Per-variable initial-exec TLS on Linux (excluding nvcc device passes): keeps
// hot callback counters off __tls_get_addr (which can re-enter libc malloc)
// without propagating -ftls-model=initial-exec via INTERFACE to nvcc, tests,
// or third-party dlopen plugins. Matches DECISIONS.md #984 static-TLS budget.
#if defined(__linux__) && !defined(__CUDACC__)
#define BPFTIME_ATTACH_TLS_IE __attribute__((tls_model("initial-exec")))
#else
#define BPFTIME_ATTACH_TLS_IE
#endif

// Used by filter to record the return value.
// Kept trivially destructible and constinit so no TU emits __cxa_thread_atexit
// (which allocates via libc calloc on first thread touch).
BPFTIME_ATTACH_TLS_IE
inline constinit thread_local override_return_set_callback
	curr_thread_override_return_callback{};
// Function address exposed while an attach callback is running.
BPFTIME_ATTACH_TLS_IE
inline thread_local uintptr_t current_thread_attach_func_ip = 0;

BPFTIME_ATTACH_TLS_IE
inline thread_local unsigned current_thread_attach_callback_depth = 0;
// Bumped once per top-level attach callback (event). Lets event-scoped helper
// caches distinguish one callback event from the next on the same thread.
BPFTIME_ATTACH_TLS_IE
inline thread_local unsigned long long
	current_thread_attach_event_generation = 0;
BPFTIME_ATTACH_TLS_IE
inline thread_local bool current_thread_attach_callbacks_suppressed = false;
inline std::atomic<bool> process_attach_callbacks_suppressed{ false };

class attach_callback_scope {
    public:
	attach_callback_scope()
		: active(!process_attach_callbacks_suppressed.load(
				 std::memory_order_acquire) &&
			 !current_thread_attach_callbacks_suppressed &&
			 current_thread_attach_callback_depth == 0)
	{
		if (active) {
			current_thread_attach_callback_depth++;
			++current_thread_attach_event_generation;
		}
	}
	~attach_callback_scope()
	{
		if (active)
			current_thread_attach_callback_depth--;
	}
	bool entered() const { return active; }

    private:
	bool active;
};

// A signal backend supplies already allocated callback state. Keep only a
// trivially initialized pointer in static TLS: accessing this path must not
// call __tls_get_addr or register a TLS destructor after late dlopen.
struct signal_callback_context {
	uintptr_t function_ip = 0;
	std::optional<uint64_t> cookie;
	void (*override_return)(uint64_t, uint64_t) noexcept = nullptr;
};
BPFTIME_ATTACH_TLS_IE
inline thread_local signal_callback_context *current_signal_callback = nullptr;
BPFTIME_ATTACH_TLS_IE
inline thread_local unsigned signal_handler_depth = 0;
#undef BPFTIME_ATTACH_TLS_IE

class attach_callback_suppression_scope {
    public:
	attach_callback_suppression_scope()
		: previous(current_thread_attach_callbacks_suppressed)
	{
		current_thread_attach_callbacks_suppressed = true;
	}
	~attach_callback_suppression_scope()
	{
		current_thread_attach_callbacks_suppressed = previous;
	}

    private:
	bool previous;
};

struct stack_walk_data {
	static constexpr size_t max_frames = 127;
	size_t count = 0;
	uint64_t frames[max_frames] = {};
};

// A wrapper function for an entry function of an ebpf program
using ebpf_run_callback = std::function<int(void *memory, size_t memory_size,
					    uint64_t *return_value)>;

// A callback to register bpf helpers
using ebpf_helper_register_callback = std::function<int(
	unsigned index, const char *name, bpftime_helper_fn func)>;
// The base of all attach implementations
class base_attach_impl {
    public:
	// Detach a certain attach entry by a local attach id
	virtual int detach_by_id(int id) = 0;

	// Create an attach entry with an ebpf callback. To avoid messing up the
	// code base, we don't use bpftime_prog here, instead, we require a
	// callback accept the same argument as bpftime_prog::run The callback
	// would be called if the attach entry is triggered. The specific attach
	// impl will be responsible for preparing arguments to the ebpf program.
	virtual int create_attach_with_ebpf_callback(
		ebpf_run_callback &&cb, const attach_private_data &private_data,
		int attach_type) = 0;

	// Allocate a new attach entry id
	int allocate_id()
	{
		return next_id++;
	}

	// Attach manager will call this function, so that attach impls could
	// register their custom helpers
	virtual void
	register_custom_helpers(ebpf_helper_register_callback register_callback)
	{
	}

	// True when this backend runs links inside a signal-handler frame.
	virtual bool runs_in_signal_context() const
	{
		return false;
	}

	/// Call some features provide by specified attach implementation.
	virtual void *call_attach_specific_function(const std::string &name,
						    void *data)
	{
		SPDLOG_WARN(
			"Not implemented yet: call_attach_specific_function");
		return nullptr;
	}

	virtual bool is_module_mapped(const char *module_name) const
	{
		(void)module_name;
		return true;
	}

	virtual ~base_attach_impl(){};

    private:
	int next_id = 1;
};
} // namespace attach
} // namespace bpftime

// The use of extern "C" allows the function to be called from C code
extern "C" {

// Set the return value of the current context
inline uint64_t bpftime_set_retval(uint64_t value) noexcept
{
	using namespace bpftime::attach;
	if (auto *ctx = current_signal_callback) {
		if (!ctx->override_return)
			return (uint64_t)-EINVAL;
		ctx->override_return(0, value);
		return 0;
	}
	if (curr_thread_override_return_callback) {
		curr_thread_override_return_callback(0, value);
	} else {
		spdlog::error(
			"Called bpftime_set_retval, but no retval callback was set");
		return (uint64_t)-EINVAL;
	}
	return 0;
}

// Override the return value of the current context
inline uint64_t bpftime_override_return(uint64_t ctx, uint64_t value) noexcept
{
	using namespace bpftime::attach;
	if (auto *signal_ctx = current_signal_callback) {
		if (!signal_ctx->override_return)
			return (uint64_t)-EINVAL;
		signal_ctx->override_return(ctx, value);
		return 0;
	}
	if (curr_thread_override_return_callback) {
		spdlog::debug("Overriding return value for ctx {:x} with {}",
			      ctx, value);
		curr_thread_override_return_callback(ctx, value);
	} else {
		spdlog::error(
			"Called bpftime_override_return, but no retval callback was set");
		return (uint64_t)-EINVAL;
	}
	return 0;
}

} // extern "C"

#endif
