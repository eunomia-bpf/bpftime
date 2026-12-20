#include "frida_internal_attach_entry.hpp"
#include <dlfcn.h>
#include <cerrno>
#include <spdlog/fmt/fmt.h>
#include <spdlog/spdlog.h>
#include <frida_register_conversion.h>
using namespace bpftime::attach;

extern "C" void *__bpftime_frida_attach_manager__override_handler();

namespace
{

namespace fmt_lib = spdlog::fmt_lib;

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

std::string describe_attach_target(void *function)
{
	Dl_info info{};
	if (dladdr(function, &info) == 0) {
		return "symbol=<unresolved>";
	}

	std::string rendered;
	if (info.dli_fname != nullptr) {
		rendered = fmt_lib::format("module={}", info.dli_fname);
	}
	if (info.dli_sname != nullptr) {
		auto symbol = fmt_lib::format("symbol={}", info.dli_sname);
		if (info.dli_saddr != nullptr) {
			auto offset =
				(uintptr_t)function - (uintptr_t)info.dli_saddr;
			symbol = fmt_lib::format("{}+0x{:x}", symbol, offset);
		}
		if (!rendered.empty()) {
			rendered = fmt_lib::format("{}, {}", rendered, symbol);
		} else {
			rendered = symbol;
		}
	}
	if (rendered.empty()) {
		return "symbol=<unresolved>";
	}
	return rendered;
}

std::string format_target_bytes(void *function, size_t byte_count = 8)
{
	auto *bytes = reinterpret_cast<const uint8_t *>(function);
	std::string rendered;
	rendered.reserve(byte_count * 3);
	for (size_t i = 0; i < byte_count; i++) {
		if (i != 0) {
			rendered += ' ';
		}
		rendered += fmt_lib::format(
			"{:02x}", static_cast<unsigned int>(bytes[i]));
	}
	return rendered;
}

std::string build_frida_attach_failure_message(const char *operation,
					       void *function, int attach_type,
					       int err)
{
	return fmt_lib::format(
		"{} failed for attach_type={} at function 0x{:x} (err={}, {}, {}, first_bytes={}). "
		"Frida may reject very short functions or unsupported signatures; "
		"try compiling the target with -O0, adding __attribute__((noinline)), "
		"or attaching to a larger wrapper.",
		operation, attach_type_to_string(attach_type),
		(uintptr_t)function, err, gum_attach_return_to_string(err),
		describe_attach_target(function),
		format_target_bytes(function));
}

// Each invocation owns its result, even for nested or concurrent calls.
// Restore the outer callback before this stack frame goes away.
struct override_scope {
	override_return_set_callback saved =
		curr_thread_override_return_callback;
	std::optional<uint64_t> result;

	override_scope() noexcept
	{
		curr_thread_override_return_callback = {
			[](void *ctx, uint64_t, uint64_t value) noexcept {
				static_cast<override_scope *>(ctx)->result =
					value;
			},
			this
		};
	}
	~override_scope()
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
			gum_make_probe_listener(on_probe<ATTACH_UPROBE_INDEX>,
						this, nullptr) :
			gum_make_call_listener(nullptr,
					       on_probe<ATTACH_URETPROBE_INDEX>,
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
		auto message = build_frida_attach_failure_message(
			"gum_interceptor_attach", function, attach_type, err);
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
		auto message = build_frida_attach_failure_message(
			"gum_interceptor_replace", function, basic_attach_type,
			err);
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
	for (auto v : user_attaches) {
		if (v->get_type() == ATTACH_UPROBE_OVERRIDE) {
			return true;
		}
	}
	return false;
}

template <int index>
void frida_internal_attach_entry::on_probe(GumInvocationContext *ctx,
					   gpointer data)
{
	attach_callback_scope scope;
	if (!scope.entered())
		return;

	auto *entry = static_cast<frida_internal_attach_entry *>(data);
	bpftime::pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(ctx->cpu_context, &regs);
	if constexpr (index != ATTACH_URETPROBE_INDEX)
		current_thread_gum_cpu_context = ctx->cpu_context;

	for (auto *attach : entry->user_attaches) {
		if (attach->get_type() != from_cb_idx_to_attach_type(index))
			continue;
		attach->run_callback<index>(regs);
		if constexpr (index == ATTACH_UPROBE_OVERRIDE_INDEX)
			break;
	}
	if constexpr (index != ATTACH_URETPROBE_INDEX)
		current_thread_gum_cpu_context.reset();
}

extern "C" void *__bpftime_frida_attach_manager__override_handler()
{
	auto *ctx = gum_interceptor_get_current_invocation();
	auto arg0 = gum_invocation_context_get_nth_argument(ctx, 0);
	auto arg1 = gum_invocation_context_get_nth_argument(ctx, 1);
	auto arg2 = gum_invocation_context_get_nth_argument(ctx, 2);
	auto arg3 = gum_invocation_context_get_nth_argument(ctx, 3);
	auto arg4 = gum_invocation_context_get_nth_argument(ctx, 4);
	using original_fn = void *(*)(void *, void *, void *, void *, void *);
	auto original = reinterpret_cast<original_fn>(ctx->function);
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
		return original(arg0, arg1, arg2, arg3, arg4);

	override_scope frame;
	frida_internal_attach_entry::on_probe<ATTACH_UPROBE_OVERRIDE_INDEX>(
		ctx, gum_invocation_context_get_replacement_data(ctx));
	if (frame.result)
		return (void *)(uintptr_t)*frame.result;
	return original(arg0, arg1, arg2, arg3, arg4);
}
