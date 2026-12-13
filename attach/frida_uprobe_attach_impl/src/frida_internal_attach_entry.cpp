#include "frida_internal_attach_entry.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include "frida_attach_entry.hpp"
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <spdlog/fmt/fmt.h>
#include <spdlog/spdlog.h>
#include <frida_register_conversion.hpp>
#if defined(__linux__) && defined(__x86_64__)
#include <sys/mman.h>
#endif
using namespace bpftime::attach;

extern "C" uint64_t __bpftime_frida_attach_manager__replace_handler();
extern "C" void *__bpftime_frida_attach_manager__override_handler();

static void uprobe_listener_on_enter(GumInvocationContext *context,
				     gpointer user_data);
static void uprobe_listener_on_leave(GumInvocationContext *context,
				     gpointer user_data);

#if defined(__linux__) && defined(__x86_64__)
namespace bpftime::attach
{
// Verify pt_regs layout matches the hand-written fast uprobe trampoline offsets.
static_assert(sizeof(bpftime::pt_regs) == 168);
static_assert(offsetof(bpftime::pt_regs, r15) == 0);
static_assert(offsetof(bpftime::pt_regs, r14) == 8);
static_assert(offsetof(bpftime::pt_regs, r13) == 16);
static_assert(offsetof(bpftime::pt_regs, r12) == 24);
static_assert(offsetof(bpftime::pt_regs, bp) == 32);
static_assert(offsetof(bpftime::pt_regs, bx) == 40);
static_assert(offsetof(bpftime::pt_regs, r11) == 48);
static_assert(offsetof(bpftime::pt_regs, r10) == 56);
static_assert(offsetof(bpftime::pt_regs, r9) == 64);
static_assert(offsetof(bpftime::pt_regs, r8) == 72);
static_assert(offsetof(bpftime::pt_regs, ax) == 80);
static_assert(offsetof(bpftime::pt_regs, cx) == 88);
static_assert(offsetof(bpftime::pt_regs, dx) == 96);
static_assert(offsetof(bpftime::pt_regs, si) == 104);
static_assert(offsetof(bpftime::pt_regs, di) == 112);
static_assert(offsetof(bpftime::pt_regs, orig_ax) == 120);
static_assert(offsetof(bpftime::pt_regs, ip) == 128);
static_assert(offsetof(bpftime::pt_regs, cs) == 136);
static_assert(offsetof(bpftime::pt_regs, flags) == 144);
static_assert(offsetof(bpftime::pt_regs, sp) == 152);
static_assert(offsetof(bpftime::pt_regs, ss) == 160);

void *frida_internal_attach_entry::dispatch_fast_uprobe(
	void *slot_ptr, const bpftime::pt_regs *regs)
{
	auto *slot = static_cast<fast_uprobe_slot *>(slot_ptr);
	if (process_attach_callbacks_suppressed.load(std::memory_order_acquire))
		return slot->original_fn;
	auto *entry = slot->entry.load(std::memory_order_acquire);
	if (entry == nullptr)
		return slot->original_fn;
	const bpftime::pt_regs *prev_regs = current_thread_fast_pt_regs;
	current_thread_fast_pt_regs = regs;
	try {
		entry->iterate_uprobe_callbacks(*regs);
	} catch (const std::exception &e) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR("frida fast uprobe callback threw: {}",
				     e.what());
	} catch (...) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR(
				"frida fast uprobe callback threw an unknown exception");
	}
	current_thread_fast_pt_regs = prev_regs;
	return slot->original_fn;
}
} // namespace bpftime::attach

extern "C" __attribute__((visibility("hidden"), used)) void *
bpftime_fast_uprobe_dispatch(void *slot_ptr, const bpftime::pt_regs *regs)
{
	return bpftime::attach::frida_internal_attach_entry::
		dispatch_fast_uprobe(slot_ptr, regs);
}

extern "C" __attribute__((visibility("hidden"))) void
bpftime_fast_uprobe_entry();
__asm__(
	".text\n"
	".hidden bpftime_fast_uprobe_entry\n"
	".globl bpftime_fast_uprobe_entry\n"
	".type bpftime_fast_uprobe_entry, @function\n"
	"bpftime_fast_uprobe_entry:\n"
	"  endbr64\n"
	"  pushfq\n"
	"  lea -312(%rsp), %rsp\n"
	"  movaps %xmm0,   0(%rsp)\n"
	"  movaps %xmm1,  16(%rsp)\n"
	"  movaps %xmm2,  32(%rsp)\n"
	"  movaps %xmm3,  48(%rsp)\n"
	"  movaps %xmm4,  64(%rsp)\n"
	"  movaps %xmm5,  80(%rsp)\n"
	"  movaps %xmm6,  96(%rsp)\n"
	"  movaps %xmm7, 112(%rsp)\n"
	"  mov %r15, 128(%rsp)\n"
	"  mov %r14, 136(%rsp)\n"
	"  mov %r13, 144(%rsp)\n"
	"  mov %r12, 152(%rsp)\n"
	"  mov %rbp, 160(%rsp)\n"
	"  mov %rbx, 168(%rsp)\n"
	"  mov %r10, 184(%rsp)\n"
	"  mov %r9,  192(%rsp)\n"
	"  mov %r8,  200(%rsp)\n"
	"  mov %rax, 208(%rsp)\n"
	"  mov %rcx, 216(%rsp)\n"
	"  mov %rdx, 224(%rsp)\n"
	"  mov %rsi, 232(%rsp)\n"
	"  mov %rdi, 240(%rsp)\n"
	"  mov 320(%rsp), %rax\n"      /* orig_r11 pushed by per-slot thunk */
	"  mov %rax, 176(%rsp)\n"      /* pt_regs.r11 */
	"  movq $0,    248(%rsp)\n"    /* pt_regs.orig_ax */
	"  mov 8(%r11), %rax\n"        /* slot->target_fn */
	"  mov %rax, 256(%rsp)\n"      /* pt_regs.ip */
	"  movq $0x33, 264(%rsp)\n"    /* pt_regs.cs = __USER_CS */
	"  mov 312(%rsp), %rax\n"      /* orig_eflags */
	"  mov %rax, 272(%rsp)\n"      /* pt_regs.flags */
	"  lea 328(%rsp), %rax\n"      /* orig_rsp at function entry */
	"  mov %rax, 280(%rsp)\n"      /* pt_regs.sp */
	"  movq $0x2b, 288(%rsp)\n"    /* pt_regs.ss = __USER_DS */
	"  mov %r11, %rdi\n"           /* arg1: slot */
	"  lea 128(%rsp), %rsi\n"      /* arg2: &pt_regs */
	"  cld\n"
	"  call bpftime_fast_uprobe_dispatch\n"
	"  mov %rax, 320(%rsp)\n"      /* place original_fn at orig_rsp - 8 */
	"  movaps   0(%rsp), %xmm0\n"
	"  movaps  16(%rsp), %xmm1\n"
	"  movaps  32(%rsp), %xmm2\n"
	"  movaps  48(%rsp), %xmm3\n"
	"  movaps  64(%rsp), %xmm4\n"
	"  movaps  80(%rsp), %xmm5\n"
	"  movaps  96(%rsp), %xmm6\n"
	"  movaps 112(%rsp), %xmm7\n"
	"  mov 128(%rsp), %r15\n"
	"  mov 136(%rsp), %r14\n"
	"  mov 144(%rsp), %r13\n"
	"  mov 152(%rsp), %r12\n"
	"  mov 160(%rsp), %rbp\n"
	"  mov 168(%rsp), %rbx\n"
	"  mov 176(%rsp), %r11\n"
	"  mov 184(%rsp), %r10\n"
	"  mov 192(%rsp), %r9\n"
	"  mov 200(%rsp), %r8\n"
	"  mov 208(%rsp), %rax\n"
	"  mov 216(%rsp), %rcx\n"
	"  mov 224(%rsp), %rdx\n"
	"  mov 232(%rsp), %rsi\n"
	"  mov 240(%rsp), %rdi\n"
	"  lea 312(%rsp), %rsp\n"
	"  popfq\n"
	"  ret\n"
	".size bpftime_fast_uprobe_entry, .-bpftime_fast_uprobe_entry\n"
	".section .note.GNU-stack,\"\",@progbits\n"
	".previous\n"
);

static bool fast_uprobe_enabled() noexcept
{
	const char *env = std::getenv("BPFTIME_FRIDA_FAST_UPROBE");
	if (env == nullptr || env[0] == '\0')
		return true;
	return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
	       std::strcmp(env, "off") != 0 && std::strcmp(env, "no") != 0;
}
#endif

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
	Dl_info info {};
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
			auto offset = (uintptr_t)function - (uintptr_t)info.dli_saddr;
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
		describe_attach_target(function), format_target_bytes(function));
}

} // namespace

bool frida_internal_attach_entry::try_attach_fast_uprobe()
{
#if defined(__linux__) && defined(__x86_64__)
	static_assert(offsetof(fast_uprobe_slot, original_fn) == 0);
	static_assert(offsetof(fast_uprobe_slot, target_fn) == 8);
	if (!fast_uprobe_enabled())
		return false;
	auto slot = std::make_unique<fast_uprobe_slot>();
	slot->target_fn = function;
	slot->entry.store(this, std::memory_order_release);

	void *page = ::mmap(nullptr, 4096, PROT_READ | PROT_WRITE,
			    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	if (page == MAP_FAILED)
		return false;
	auto *p = static_cast<uint8_t *>(page);
	size_t i = 0;
	// endbr64 (CET/IBT landing pad; NOP on pre-CET CPUs)
	p[i++] = 0xf3;
	p[i++] = 0x0f;
	p[i++] = 0x1e;
	p[i++] = 0xfa;
	// push %r11
	p[i++] = 0x41;
	p[i++] = 0x53;
	// movabs $slot, %r11
	p[i++] = 0x49;
	p[i++] = 0xbb;
	const uint64_t slot_addr =
		static_cast<uint64_t>(reinterpret_cast<uintptr_t>(slot.get()));
	std::memcpy(p + i, &slot_addr, sizeof(slot_addr));
	i += sizeof(slot_addr);
	// jmp *0(%rip) followed by 64-bit address of bpftime_fast_uprobe_entry
	p[i++] = 0xff;
	p[i++] = 0x25;
	const uint32_t disp0 = 0;
	std::memcpy(p + i, &disp0, sizeof(disp0));
	i += sizeof(disp0);
	const uint64_t entry_addr = static_cast<uint64_t>(
		reinterpret_cast<uintptr_t>(&bpftime_fast_uprobe_entry));
	std::memcpy(p + i, &entry_addr, sizeof(entry_addr));
	if (::mprotect(page, 4096, PROT_READ | PROT_EXEC) != 0) {
		::munmap(page, 4096);
		return false;
	}

	gum_interceptor_begin_transaction(interceptor);
	const GumReplaceReturn rr = gum_interceptor_replace_fast(
		interceptor, function, page, &slot->original_fn, nullptr);
	gum_interceptor_end_transaction(interceptor);
	if (rr != GUM_REPLACE_OK || slot->original_fn == nullptr) {
		::munmap(page, 4096);
		SPDLOG_DEBUG(
			"gum_interceptor_replace_fast declined {} (err={}); falling back to probe listener",
			describe_attach_target(function), (int)rr);
		return false;
	}
	fast_slot = std::move(slot);
	fast_thunk = page;
	fast_uprobe_active = true;
	return true;
#else
	return false;
#endif
}

void frida_internal_attach_entry::detach_fast_uprobe()
{
#if defined(__linux__) && defined(__x86_64__)
	if (!fast_uprobe_active)
		return;
	if (fast_slot != nullptr)
		fast_slot->entry.store(nullptr, std::memory_order_release);
	gum_interceptor_begin_transaction(interceptor);
	gum_interceptor_revert(interceptor, function);
	gum_interceptor_end_transaction(interceptor);
	fast_uprobe_active = false;
	if (process_attach_callbacks_suppressed.load(
		    std::memory_order_acquire)) {
		// Process teardown may still have detached threads executing
		// the thunk or slot; leave both mapped for OS cleanup.
		fast_thunk = nullptr;
		(void)fast_slot.release();
		return;
	}
	if (fast_thunk != nullptr) {
		::munmap(fast_thunk, 4096);
		fast_thunk = nullptr;
	}
	fast_slot.reset();
#endif
}

void frida_internal_attach_entry::ensure_listener(int attach_type)
{
	if (attach_type != ATTACH_UPROBE && attach_type != ATTACH_URETPROBE)
		return;
	if (attach_type == ATTACH_UPROBE) {
		if (fast_uprobe_active || uprobe_listener != nullptr)
			return;
		if (uretprobe_listener == nullptr && try_attach_fast_uprobe())
			return;
	}
	if (attach_type == ATTACH_URETPROBE && uretprobe_listener != nullptr)
		return;

	// Downgrade from replace_fast to standard probe+call listeners when a
	// uretprobe is attached onto a function that already has a fast uprobe.
	if (attach_type == ATTACH_URETPROBE && fast_uprobe_active) {
		detach_fast_uprobe();
		auto *entry_listener = gum_make_probe_listener(
			uprobe_listener_on_enter, this, nullptr);
		if (entry_listener == nullptr)
			throw std::runtime_error(
				"Unable to create Frida listener");
		gum_interceptor_begin_transaction(interceptor);
		if (int err = gum_interceptor_attach(interceptor, function,
						     entry_listener, nullptr);
		    err < 0) {
			auto message = build_frida_attach_failure_message(
				"gum_interceptor_attach", function,
				ATTACH_UPROBE, err);
			g_object_unref(entry_listener);
			gum_interceptor_end_transaction(interceptor);
			SPDLOG_ERROR("{}", message);
			throw std::runtime_error(message);
		}
		gum_interceptor_end_transaction(interceptor);
		uprobe_listener = entry_listener;
	}

	auto **slot = attach_type == ATTACH_UPROBE ? &uprobe_listener :
						     &uretprobe_listener;
	if (*slot != nullptr)
		return;
	*slot = attach_type == ATTACH_UPROBE ?
			gum_make_probe_listener(uprobe_listener_on_enter, this,
						nullptr) :
			gum_make_call_listener(nullptr, uprobe_listener_on_leave,
					       this, nullptr);
	if (*slot == nullptr)
		throw std::runtime_error("Unable to create Frida listener");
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
		throw std::runtime_error(message);
	}
	gum_interceptor_end_transaction(interceptor);
}

frida_internal_attach_entry::frida_internal_attach_entry(
	void *function, int basic_attach_type, GumInterceptor *interceptor)
	: function(function)
{
	this->interceptor = interceptor;
	override_return_callback = nullptr;
	if (basic_attach_type == ATTACH_UPROBE ||
	    basic_attach_type == ATTACH_URETPROBE) {
		ensure_listener(basic_attach_type);
	} else if (basic_attach_type == ATTACH_UPROBE_OVERRIDE) {
		gum_interceptor_begin_transaction(interceptor);
		GumReplaceOptions options = {};
		options.replacement_data = this;
		if (int err = gum_interceptor_replace(
			    interceptor, function,
			    (void *)__bpftime_frida_attach_manager__override_handler,
			    nullptr, &options);
		    err < 0) {
			auto message = build_frida_attach_failure_message(
				"gum_interceptor_replace", function,
				basic_attach_type, err);
			gum_interceptor_end_transaction(interceptor);
			SPDLOG_ERROR("{}", message);
			throw std::runtime_error(message);
		}
		gum_interceptor_end_transaction(interceptor);
		override_return_callback = override_return_set_callback(
			[&](uint64_t ctx, uint64_t v) {
				SPDLOG_DEBUG(
					"Frida attach manager: received override return, value {}, context {:x}",
					v, ctx);
				is_overrided = true;
				user_ret = v;
				user_ret_ctx = ctx;
			});
	}
	this->interceptor = (GumInterceptor *)g_object_ref(interceptor);
}

frida_internal_attach_entry::~frida_internal_attach_entry()
{
	SPDLOG_DEBUG("Destroy internal attach at {:x}", (uintptr_t)function);
	if (fast_uprobe_active) {
		detach_fast_uprobe();
	} else {
		for (auto *listener : { uprobe_listener, uretprobe_listener }) {
			if (listener != nullptr) {
				gum_interceptor_detach(interceptor, listener);
				g_object_unref(listener);
			}
		}
		if (!uprobe_listener && !uretprobe_listener) {
			gum_interceptor_revert(interceptor, function);
			SPDLOG_DEBUG("Reverted function replace");
		}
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

void frida_internal_attach_entry::run_filter_callback(const pt_regs &regs) const
{
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return;

	for (auto v : user_attaches) {
		if (v->get_type() == ATTACH_UPROBE_OVERRIDE) {
			v->run_callback<ATTACH_UPROBE_OVERRIDE_INDEX>(regs);
			// There should be at most one filter attach..
			return;
		}
	}
	SPDLOG_ERROR(
		"Filter attach not found at function {:x}, but try to get filter callback",
		(uintptr_t)function);
	throw std::runtime_error("Unable to find filter callback");
}

void frida_internal_attach_entry::iterate_uprobe_callbacks(
	const pt_regs &regs) const
{
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return;

	for (auto v : user_attaches) {
		if (v->get_type() == ATTACH_UPROBE) {
			v->run_callback<ATTACH_UPROBE_INDEX>(regs);
		}
	}
}

void frida_internal_attach_entry::iterate_uretprobe_callbacks(
	const pt_regs &regs) const
{
	attach_callback_scope callback_scope;
	if (!callback_scope.entered())
		return;

	for (auto v : user_attaches) {
		if (v->get_type() == ATTACH_URETPROBE) {
			v->run_callback<ATTACH_URETPROBE_INDEX>(regs);
		}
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
	hook_entry->is_overrided = false;
	curr_thread_override_return_callback =
		hook_entry->override_return_callback;

	SPDLOG_DEBUG("Setting current thread gum cpu context");
	current_thread_gum_cpu_context = ctx->cpu_context;

	// run_filter_callback and the BPF callback chain can throw, and an
	// exception escaping this frida-gum C frame would call std::terminate
	// and kill the host. On failure run the original function instead.
	try {
		hook_entry->run_filter_callback(regs);
		SPDLOG_DEBUG("Resetting current thread gum cpu context");
		current_thread_gum_cpu_context.reset();
		if (hook_entry->is_overrided) {
			auto value = (uintptr_t)hook_entry->user_ret;
			SPDLOG_DEBUG("Using override return value: {}", value);
			return (void *)value;
		}
	} catch (const std::exception &e) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR("frida override callback threw: {}",
				     e.what());
		current_thread_gum_cpu_context.reset();
	} catch (...) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR(
				"frida override callback threw an unknown exception");
		current_thread_gum_cpu_context.reset();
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

	// Same C-frame hazard as the override handler: a throw here would
	// terminate the host, so a failed callback drops one event.
	try {
		SPDLOG_DEBUG("Setting current thread gum cpu context");
		current_thread_gum_cpu_context = ctx->cpu_context;
		hook_entry->iterate_uprobe_callbacks(regs);
	} catch (const std::exception &e) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR("frida uprobe callback threw: {}",
				     e.what());
	} catch (...) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR(
				"frida uprobe callback threw an unknown exception");
	}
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
	try {
		hook_entry->iterate_uretprobe_callbacks(regs);
	} catch (const std::exception &e) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR("frida uretprobe callback threw: {}",
				     e.what());
	} catch (...) {
		if (!process_attach_callbacks_suppressed.load(
			    std::memory_order_acquire))
			SPDLOG_ERROR(
				"frida uretprobe callback threw an unknown exception");
	}
}
