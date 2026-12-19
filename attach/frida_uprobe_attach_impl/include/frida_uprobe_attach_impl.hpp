/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _BPFTIME_FRIDA_ATTACH_MANAGER_HPP
#define _BPFTIME_FRIDA_ATTACH_MANAGER_HPP

#include "frida_flat_tables.hpp"
#include "frida_register_def.hpp"
#include <base_attach_impl.hpp>
#include <array>
#include <new>
#include <optional>
#include <variant>
namespace bpftime
{
namespace attach
{
// An attach type that was invoked when the attached function return, receiving
// the return value of that function
constexpr int ATTACH_UPROBE = 6;
// An attach type that was invoked when the attached function was invoked,
// receiving the input args of that function
constexpr int ATTACH_URETPROBE = 7;
// An attach type that was 	run before the original function was invoked.
// Use bpf_override_return to set the return value of the function. If the
// return value is set, the original function will not be invoked.
constexpr int ATTACH_UPROBE_OVERRIDE = 1008;
// Replace the hooked function with the provided callback
constexpr int ATTACH_UREPLACE = 1009;

constexpr int ATTACH_UPROBE_INDEX = 0;
constexpr int ATTACH_URETPROBE_INDEX = 1;
constexpr int ATTACH_UPROBE_OVERRIDE_INDEX = 2;

// Direct, allocation-free callback: a plain function pointer plus an opaque
// context pointer. The implementation never owns the pointed-to state; a
// caller that captures variables keeps them alive for the lifetime of the
// attach, matching the previous owning-callback capture contract.
using frida_direct_fn = void (*)(const pt_regs &regs, void *ctx);
struct frida_direct_callback {
	frida_direct_fn fn = nullptr;
	void *ctx = nullptr;

	constexpr explicit operator bool() const noexcept
	{
		return fn != nullptr;
	}
};
// Direct callback type for the uprobe attach entries. The argument `regs` will
// be the register state when the function entries
using uprobe_callback = frida_direct_callback;
// Direct callback type for the uretprobe attach entries. The argument `regs`
// will be the register state when the function exits
using uretprobe_callback = frida_direct_callback;
// Direct callback type for the uprobe override attach entries. The argument
// `regs` will be the register state when the function entries. When this was
using uprobe_override_callback = frida_direct_callback;
using callback_variant = std::variant<frida_direct_callback,
				      frida_direct_callback,
				      frida_direct_callback>;
// Wrap a named callable (lambda or functor whose lifetime spans the attach)
// into a direct callback. Temporary callables are intentionally rejected:
// storing a context pointer to a destroyed temporary would dangle.
template <class F>
frida_direct_callback frida_callback(F &cb) noexcept
{
	return { +[](const pt_regs &regs, void *ctx) {
		(*static_cast<F *>(ctx))(regs);
	}, &cb };
}

struct ebpf_callback_args {
	ebpf_run_callback ebpf_cb;
	// Used to record the attach type
	int attach_type;
};

// Callback of a attach entry can be either a function that accept pt_regs, or a
// function that accept arguments to the ebpf program
using frida_attach_entry_callback =
	std::variant<callback_variant, ebpf_callback_args>;

#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
extern thread_local std::optional<void *> current_thread_gum_cpu_context;
// The frida uprobe attach implementation
class frida_attach_impl final : public base_attach_impl {
    public:
	explicit frida_attach_impl(bool use_fuzzy_backtracer = false);
	~frida_attach_impl() override;
	// Create a uprobe attach entry at the specified address
	int create_uprobe_at(void *func_addr, uprobe_callback cb);
	// Create a uretprobe attach entry at the specified address
	int create_uretprobe_at(void *func_addr, uretprobe_callback cb);
	// Create a uprobe override attach entry at the specified address
	int create_uprobe_override_at(void *func_addr,
				      uprobe_override_callback cb);
	// Attach at a certain function, with a ebpf function as callback
	int attach_at_with_ebpf_callback(void *func_addr,
					 ebpf_callback_args &&cb);
	// Detach all attach entry at a specified function address
	int detach_by_func_addr(const void *func);

	// Virtual functions
	int detach_by_id(int id) override;
	// Create an attach entry with ebpf callback. Frida runtime attach
	// failures return a negative errno so other runtime links stay active.
	// Direct native-callback creation APIs retain their error-code contract.
	int create_attach_with_ebpf_callback(
		ebpf_run_callback &&cb, const attach_private_data &private_data,
		int attach_type) override;
	frida_attach_impl(const frida_attach_impl &) = delete;
	frida_attach_impl &operator=(const frida_attach_impl &) = delete;
	void register_custom_helpers(
		ebpf_helper_register_callback register_callback) override;
	void *call_attach_specific_function(const char *name,
					    void *data) override;
	bool is_module_mapped(const char *module_name) const override;

    private:
	void *interceptor;
	void *backtracer = nullptr;
	// Flat fixed-capacity registry. A null slot is free; the attach id is
	// the slot index plus one, so ids stay bounded by concurrent attaches.
	std::array<class frida_attach_entry *, FRIDA_MAX_ATTACH_ENTRIES>
		attach_slots{};
	std::array<class frida_internal_attach_entry *,
		   FRIDA_MAX_ATTACH_ENTRIES>
		internal_slots{};
	bool use_fuzzy_backtracer;

	friend class frida_internal_attach_entry;
	int attach_at(void *func_addr, frida_attach_entry_callback &&cb);
	int alloc_attach_slot();
	class frida_internal_attach_entry *
	find_internal_attach(void *func_addr) const noexcept;
};
} // namespace attach
} // namespace bpftime

#endif
