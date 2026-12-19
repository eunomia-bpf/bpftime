#include "frida_internal_attach_entry.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include "frida_attach_entry.hpp"
#include <dlfcn.h>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <frida_register_conversion.hpp>
using namespace bpftime::attach;

extern "C" uint64_t __bpftime_frida_attach_manager__replace_handler();
extern "C" void *__bpftime_frida_attach_manager__override_handler();

static void uprobe_listener_on_enter(GumInvocationContext *context,
				     gpointer user_data);
static void uprobe_listener_on_leave(GumInvocationContext *context,
				     gpointer user_data);

namespace
{

const char *attach_type_to_string(int attach_type)
{
	switch (attach_type) {
	case ATTACH_UPROBE:
		return "uprobe";
	case ATTACH_URETPROBE:
		return "uretprobe";
	case ATTACH_UPROBE_OVERRIDE:
		return "uprobe_override";
	default:
		return "unknown";
	}
}

const char *gum_attach_return_to_string(int err)
{
	switch ((GumAttachReturn)err) {
	case GUM_ATTACH_OK:
		return "GUM_ATTACH_OK";
	case GUM_ATTACH_WRONG_SIGNATURE:
		return "GUM_ATTACH_WRONG_SIGNATURE";
	case GUM_ATTACH_ALREADY_ATTACHED:
		return "GUM_ATTACH_ALREADY_ATTACHED";
	case GUM_ATTACH_POLICY_VIOLATION:
		return "GUM_ATTACH_POLICY_VIOLATION";
	case GUM_ATTACH_WRONG_TYPE:
		return "GUM_ATTACH_WRONG_TYPE";
	default:
		return "GUM_ATTACH_UNKNOWN";
	}
}

// Render the dladdr identity of the hook target into the fixed diagnostic
// buffer. Returns the number of bytes that would be written.
static int describe_attach_target(void *function, char *out, size_t out_size)
{
	Dl_info info {};
	if (dladdr(function, &info) == 0) {
		return std::snprintf(out, out_size, "symbol=<unresolved>");
	}
	const char *module = info.dli_fname != nullptr ? info.dli_fname : "";
	if (info.dli_sname == nullptr) {
		if (info.dli_fname != nullptr)
			return std::snprintf(out, out_size, "module=%s",
					    module);
		return std::snprintf(out, out_size, "symbol=<unresolved>");
	}
	if (info.dli_saddr != nullptr) {
		const auto offset =
			(uintptr_t)function - (uintptr_t)info.dli_saddr;
		return std::snprintf(out, out_size,
				     "module=%s, symbol=%s+0x%lx", module,
				     info.dli_sname, (unsigned long)offset);
	}
	return std::snprintf(out, out_size, "module=%s, symbol=%s", module,
			     info.dli_sname);
}

static int format_target_bytes(void *function, char *out, size_t out_size,
			       size_t byte_count = 8)
{
	auto *bytes = reinterpret_cast<const uint8_t *>(function);
	size_t used = 0;
	for (size_t i = 0; i < byte_count && used < out_size; i++) {
		int written = std::snprintf(
			out + used, out_size - used, i == 0 ? "%02x" : " %02x",
			(unsigned int)bytes[i]);
		if (written < 0)
			return written;
		used += (size_t)written;
	}
	return (int)used;
}

static int build_frida_attach_failure_message(
	const char *operation, void *function, int attach_type, int err,
	char *out, size_t out_size)
{
	char target[FRIDA_MAX_DIAGNOSTIC];
	char first_bytes[8 * 3 + 1];
	describe_attach_target(function, target, sizeof(target));
	format_target_bytes(function, first_bytes, sizeof(first_bytes));
	return std::snprintf(
		out, out_size,
		"%s failed for attach_type=%s at function 0x%lx (err=%d, %s, %s, first_bytes=%s). "
		"Frida may reject very short functions or unsupported signatures; "
		"try compiling the target with -O0, adding __attribute__((noinline)), "
		"or attaching to a larger wrapper.",
		operation, attach_type_to_string(attach_type),
		(unsigned long)function, err,
		gum_attach_return_to_string(err), target, first_bytes);
}

// Per-thread override scratch. The old per-function fields raced when
// concurrent invocations reset, wrote and read them (#1412). Trivially
// destructible, so the first touch needs no heap allocation or TLS dtor.
struct frida_override_invocation_state {
	bool is_overrided = false;
	uint64_t user_ret = 0;
};
static_assert(
	std::is_trivially_destructible_v<frida_override_invocation_state>);

#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
constinit thread_local frida_override_invocation_state
	current_thread_override_state{};

void set_current_thread_override_return(void *, uint64_t ctx,
					uint64_t value) noexcept
{
	SPDLOG_DEBUG(
		"Frida attach manager: received override return, value {}, context {:x}",
		value, ctx);
	current_thread_override_state.is_overrided = true;
	current_thread_override_state.user_ret = value;
}

// Saves the outer frame's override state on the stack so nested hooks on the
// same thread restore it exactly as they found it.
struct override_invocation_guard {
	frida_override_invocation_state saved;
	override_invocation_guard() noexcept
		: saved(current_thread_override_state)
	{
		current_thread_override_state = {};
	}
	~override_invocation_guard() noexcept
	{
		current_thread_override_state = saved;
	}
};

// Saves the per-thread override-return callback on entry and restores the
// previous value on every exit path (override early-return and exceptions
// included), so one hook never leaves its callback installed for later hooks.
struct override_return_scope_guard {
	override_return_set_callback saved;
	explicit override_return_scope_guard(
		override_return_set_callback next) noexcept
		: saved(curr_thread_override_return_callback)
	{
		curr_thread_override_return_callback = next;
	}
	~override_return_scope_guard() noexcept
	{
		curr_thread_override_return_callback = saved;
	}
};

} // namespace

int frida_internal_attach_entry::ensure_listener(int attach_type)
{
	if (attach_type != ATTACH_UPROBE && attach_type != ATTACH_URETPROBE)
		return 0;
	auto **slot = attach_type == ATTACH_UPROBE ? &uprobe_listener :
						     &uretprobe_listener;
	if (*slot != nullptr)
		return 0;
	*slot = attach_type == ATTACH_UPROBE ?
			gum_make_probe_listener(uprobe_listener_on_enter, this,
						nullptr) :
			gum_make_call_listener(nullptr, uprobe_listener_on_leave,
					       this, nullptr);
	if (*slot == nullptr) {
		SPDLOG_ERROR(
			"Unable to create Frida listener for attach_type={} at function 0x{:x}",
			attach_type_to_string(attach_type),
			(uintptr_t)function);
		return -ENOMEM;
	}
	gum_interceptor_begin_transaction(interceptor);
	if (int err = gum_interceptor_attach(interceptor, function, *slot,
					     nullptr);
	    err < 0) {
		char message[FRIDA_MAX_DIAGNOSTIC];
		build_frida_attach_failure_message(
			"gum_interceptor_attach", function, attach_type, err,
			message, sizeof(message));
		g_object_unref(*slot);
		*slot = nullptr;
		gum_interceptor_end_transaction(interceptor);
		SPDLOG_ERROR("{}", message);
		return -EINVAL;
	}
	gum_interceptor_end_transaction(interceptor);
	return 0;
}

frida_internal_attach_entry::frida_internal_attach_entry(
	void *function, GumInterceptor *interceptor)
	: function(function),
	  interceptor((GumInterceptor *)g_object_ref(interceptor))
{
}

int frida_internal_attach_entry::init(int basic_attach_type)
{
	if (basic_attach_type == ATTACH_UPROBE ||
	    basic_attach_type == ATTACH_URETPROBE)
		return ensure_listener(basic_attach_type);
	if (basic_attach_type != ATTACH_UPROBE_OVERRIDE)
		return 0;
	gum_interceptor_begin_transaction(interceptor);
	GumReplaceOptions options = {};
	options.replacement_data = this;
	int err = gum_interceptor_replace(
		interceptor, function,
		(void *)__bpftime_frida_attach_manager__override_handler,
		nullptr, &options);
	if (err < 0) {
		char message[FRIDA_MAX_DIAGNOSTIC];
		build_frida_attach_failure_message(
			"gum_interceptor_replace", function, basic_attach_type,
			err, message, sizeof(message));
		gum_interceptor_end_transaction(interceptor);
		SPDLOG_ERROR("{}", message);
		return -EINVAL;
	}
	gum_interceptor_end_transaction(interceptor);
	is_replaced = true;
	return 0;
}

frida_internal_attach_entry::~frida_internal_attach_entry()
{
	SPDLOG_DEBUG("Destroy internal attach at {:x}", (uintptr_t)function);
	if (interceptor == nullptr)
		return;
	for (auto *listener : { uprobe_listener, uretprobe_listener }) {
		if (listener != nullptr) {
			gum_interceptor_detach(interceptor, listener);
			g_object_unref(listener);
		}
	}
	if (is_replaced) {
		gum_interceptor_revert(interceptor, function);
		SPDLOG_DEBUG("Reverted function replace");
	}
	g_object_unref(interceptor);
	SPDLOG_DEBUG("Destructor of frida_internal_attach_entry exiting..");
}

bool frida_internal_attach_entry::has_override() const
{
	for (std::size_t i = 0; i < user_attach_count; i++) {
		if (user_attaches[i]->get_type() == ATTACH_UPROBE_OVERRIDE)
			return true;
	}
	return false;
}

void frida_internal_attach_entry::run_filter_callback(const pt_regs &regs) const
{
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return;

	for (std::size_t i = 0; i < user_attach_count; i++) {
		auto *v = user_attaches[i];
		if (v->get_type() == ATTACH_UPROBE_OVERRIDE) {
			v->run_callback<ATTACH_UPROBE_OVERRIDE_INDEX>(regs);
			// There should be at most one filter attach..
			return;
		}
	}
	SPDLOG_ERROR(
		"Filter attach not found at function {:x}, but try to get filter callback",
		(uintptr_t)function);
}

void frida_internal_attach_entry::iterate_uprobe_callbacks(
	const pt_regs &regs) const
{
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return;

	for (std::size_t i = 0; i < user_attach_count; i++) {
		auto *v = user_attaches[i];
		if (v->get_type() == ATTACH_UPROBE)
			v->run_callback<ATTACH_UPROBE_INDEX>(regs);
	}
}

void frida_internal_attach_entry::iterate_uretprobe_callbacks(
	const pt_regs &regs) const
{
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return;

	for (std::size_t i = 0; i < user_attach_count; i++) {
		auto *v = user_attaches[i];
		if (v->get_type() == ATTACH_URETPROBE)
			v->run_callback<ATTACH_URETPROBE_INDEX>(regs);
	}
}

typedef void *(*ufunc_func)(void *r1, void *r2, void *r3, void *r4, void *r5);

extern "C" void *__bpftime_frida_attach_manager__override_handler()
{
	GumInvocationContext *ctx;
	bpftime::pt_regs regs;

	ctx = gum_interceptor_get_current_invocation();
	auto arg0 = gum_invocation_context_get_nth_argument(ctx, 0);
	auto arg1 = gum_invocation_context_get_nth_argument(ctx, 1);
	auto arg2 = gum_invocation_context_get_nth_argument(ctx, 2);
	auto arg3 = gum_invocation_context_get_nth_argument(ctx, 3);
	auto arg4 = gum_invocation_context_get_nth_argument(ctx, 4);
	ufunc_func func = (ufunc_func)ctx->function;
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
		return func((void *)arg0, (void *)arg1, (void *)arg2,
			    (void *)arg3, (void *)arg4);

	convert_gum_cpu_context_to_pt_regs(*ctx->cpu_context, regs);
	auto hook_entry = (frida_internal_attach_entry *)
		gum_invocation_context_get_replacement_data(ctx);
	override_invocation_guard invocation_guard;
	override_return_scope_guard override_guard(
		{ set_current_thread_override_return, nullptr });

	SPDLOG_DEBUG("Setting current thread gum cpu context");
	current_thread_gum_cpu_context = ctx->cpu_context;

	hook_entry->run_filter_callback(regs);
	SPDLOG_DEBUG("Resetting current thread gum cpu context");
	current_thread_gum_cpu_context.reset();
	if (current_thread_override_state.is_overrided) {
		auto value =
			(uintptr_t)current_thread_override_state.user_ret;
		SPDLOG_DEBUG("Using override return value: {}", value);
		return (void *)value;
	}
	return func((void *)arg0, (void *)arg1, (void *)arg2, (void *)arg3,
		    (void *)arg4);
}

static void uprobe_listener_on_enter(GumInvocationContext *ctx,
				     gpointer user_data)
{
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
		return;
	auto *hook_entry = static_cast<frida_internal_attach_entry *>(user_data);
	SPDLOG_TRACE("Handle uprobe at uprobe_listener_on_enter");
	bpftime::pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(*ctx->cpu_context, regs);

	SPDLOG_DEBUG("Setting current thread gum cpu context");
	current_thread_gum_cpu_context = ctx->cpu_context;
	hook_entry->iterate_uprobe_callbacks(regs);
	SPDLOG_DEBUG("Resetting current thread gum cpu context");
	current_thread_gum_cpu_context.reset();
}

static void uprobe_listener_on_leave(GumInvocationContext *ctx,
				     gpointer user_data)
{
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
		return;
	auto *hook_entry = static_cast<frida_internal_attach_entry *>(user_data);
	SPDLOG_TRACE("Handle uretprobe at uprobe_listener_on_leave");
	bpftime::pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(*ctx->cpu_context, regs);
	hook_entry->iterate_uretprobe_callbacks(regs);
}
