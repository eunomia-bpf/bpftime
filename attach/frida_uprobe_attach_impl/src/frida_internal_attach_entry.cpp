#include "frida_internal_attach_entry.hpp"
#include <algorithm>
#include <dlfcn.h>
#include <cerrno>
#include <spdlog/fmt/fmt.h>
#include <spdlog/spdlog.h>
#include <frida_register_conversion.h>
using namespace bpftime::attach;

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

int frida_attach_impl::target::install(int type)
{
	if (std::any_of(callbacks.begin(), callbacks.end(), [](auto *a) {
		    return a->type == ATTACH_UPROBE_OVERRIDE;
	    })) {
		SPDLOG_ERROR("Function {} already has a replacement",
			     gum.function);
		return -EEXIST;
	}

	int err = 0;
	if (type == ATTACH_UPROBE)
		err = frida_listen(&gum, false, on_probe<ATTACH_UPROBE>, this);
	else if (type == ATTACH_URETPROBE)
		err = frida_listen(&gum, true, on_probe<ATTACH_URETPROBE>,
				   this);
	else if (callbacks.empty() && type == ATTACH_UPROBE_OVERRIDE)
		err = frida_replace(&gum, (void *)override_handler, this);
	if (err == -ENOMEM) {
		SPDLOG_ERROR(
			"Unable to create Frida listener for attach_type={} at function 0x{:x}",
			attach_type_to_string(type), (uintptr_t)gum.function);
		return err;
	}
	if (err < 0) {
		const char *op = type == ATTACH_UPROBE_OVERRIDE ?
					 "gum_interceptor_replace" :
					 "gum_interceptor_attach";
		SPDLOG_ERROR("{}", build_frida_attach_failure_message(
					   op, gum.function, type, err));
		return -EINVAL;
	}
	return 0;
}

template <int type>
void frida_attach_impl::target::on_probe(GumInvocationContext *ctx,
					 gpointer data)
{
	attach_callback_scope scope;
	if (!scope.entered())
		return;

	auto *self = static_cast<target *>(data);
	bpftime::pt_regs regs;
	convert_gum_cpu_context_to_pt_regs(ctx->cpu_context, &regs);
	if constexpr (type != ATTACH_URETPROBE)
		current_thread_gum_cpu_context = ctx->cpu_context;

	const auto previous = current_thread_attach_func_ip;
	for (auto *attach : self->callbacks) {
		if (attach->type != type)
			continue;
		current_thread_attach_func_ip =
			type == ATTACH_UPROBE_OVERRIDE ?
				0 :
				(uintptr_t)self->gum.function;
		if (auto *fn = std::get_if<uprobe_callback>(&attach->fn))
			(*fn)(regs);
		else if (auto *run =
				 std::get_if<ebpf_run_callback>(&attach->fn)) {
			uint64_t ret = 0;
			int err = (*run)(&regs, sizeof(regs), &ret);
			if (err < 0)
				SPDLOG_ERROR("Unable to run ebpf callback: {}",
					     err);
		}
	}
	current_thread_attach_func_ip = previous;
	if constexpr (type != ATTACH_URETPROBE)
		current_thread_gum_cpu_context.reset();
}

void *frida_attach_impl::target::override_handler()
{
	auto *ctx = gum_interceptor_get_current_invocation();
	auto arg0 = gum_invocation_context_get_nth_argument(ctx, 0);
	auto arg1 = gum_invocation_context_get_nth_argument(ctx, 1);
	auto arg2 = gum_invocation_context_get_nth_argument(ctx, 2);
	auto arg3 = gum_invocation_context_get_nth_argument(ctx, 3);
	auto arg4 = gum_invocation_context_get_nth_argument(ctx, 4);
	using original_fn = void *(*)(void *, void *, void *, void *, void *);
	auto original = reinterpret_cast<original_fn>(ctx->function);
	if (!process_attach_callbacks_suppressed.load(
		    std::memory_order_acquire)) {
		override_scope frame;
		on_probe<ATTACH_UPROBE_OVERRIDE>(
			ctx, gum_invocation_context_get_replacement_data(ctx));
		if (frame.result)
			return (void *)(uintptr_t)*frame.result;
	}
	return original(arg0, arg1, arg2, arg3, arg4);
}
