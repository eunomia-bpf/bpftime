/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
// Attach type ids, callback signatures and variant tags shared by every
// userspace uprobe backend (Frida interceptor, SIGTRAP breakpoint, ...).
#ifndef _BPFTIME_UPROBE_ATTACH_TYPES_HPP
#define _BPFTIME_UPROBE_ATTACH_TYPES_HPP

#include "base_attach_impl.hpp"
#include "bpftime_pt_regs.hpp"
#include <functional>
#include <variant>

namespace bpftime
{
namespace attach
{
// An attach type invoked when the attached function is entered.
constexpr int ATTACH_UPROBE = 6;
// An attach type invoked when the attached function returns.
constexpr int ATTACH_URETPROBE = 7;
// Run before the original function; bpf_override_return skips the body.
constexpr int ATTACH_UPROBE_OVERRIDE = 1008;
// Replace the hooked function with the provided callback.
constexpr int ATTACH_UREPLACE = 1009;

constexpr int ATTACH_UPROBE_INDEX = 0;
constexpr int ATTACH_URETPROBE_INDEX = 1;
constexpr int ATTACH_UPROBE_OVERRIDE_INDEX = 2;

// Allocation-free native callback: a function pointer plus an opaque caller
// context. The caller keeps the referenced state alive for the attach's
// lifetime, so hot-path uprobe dispatch needs no heap allocation or RTTI.
using direct_attach_fn = void (*)(const pt_regs &regs, void *ctx);
struct direct_attach_callback {
	direct_attach_fn fn = nullptr;
	void *ctx = nullptr;
};
// The argument `regs` is the register state at the function entry (or exit
// for uretprobe callbacks).
using uprobe_callback = direct_attach_callback;
using uretprobe_callback = direct_attach_callback;
using uprobe_override_callback = direct_attach_callback;
using callback_variant =
	std::variant<direct_attach_callback, direct_attach_callback,
		     direct_attach_callback>;
// Wrap a named callable into a direct callback. Only lvalues are accepted so
// the context pointer can never dangle on a destroyed temporary.
template <class F> direct_attach_callback frida_callback(F &cb) noexcept
{
	return { +[](const pt_regs &regs, void *ctx) {
			(*static_cast<F *>(ctx))(regs);
		},
		 &cb };
}

struct ebpf_callback_args {
	ebpf_run_callback ebpf_cb;
	// Used to record the attach type
	int attach_type;
};

// A callback can be a direct native callback or an ebpf program callback.
using uprobe_attach_entry_callback =
	std::variant<callback_variant, ebpf_callback_args>;

// Helper ids registered through register_custom_helpers.
constexpr int BPF_FUNC_get_func_arg = 183;
constexpr int BPF_FUNC_get_func_ret = 184;
constexpr int BPF_FUNC_get_retval = 186;

// Transform from callback variant index to attach type.
inline int from_cb_idx_to_attach_type(int idx)
{
	switch (idx) {
	case ATTACH_UPROBE_INDEX:
		return ATTACH_UPROBE;
	case ATTACH_URETPROBE_INDEX:
		return ATTACH_URETPROBE;
	case ATTACH_UPROBE_OVERRIDE_INDEX:
		return ATTACH_UPROBE_OVERRIDE;
	default:
		SPDLOG_ERROR("Unreachable branch reached!");
		return -1;
	}
}

// Wrap an ebpf callback into an override callback: after the program runs,
// its return value is installed through bpftime_set_retval().
inline ebpf_run_callback make_ureplace_callback(ebpf_run_callback cb)
{
	return [cb = std::move(cb)](void *memory, size_t memory_size,
				    uint64_t *return_value) -> int {
		int err = cb(memory, memory_size, return_value);
		if (err < 0)
			return err;
		bpftime_set_retval(*return_value);
		return err;
	};
}

// Route an ebpf callback to the backend's attach function. UREPLACE is an
// override that installs the program's return value itself.
template <typename AttachFn>
inline int dispatch_uprobe_attach(AttachFn &&do_attach, void *addr,
				  ebpf_run_callback &&cb, int attach_type)
{
	if (attach_type == ATTACH_UPROBE || attach_type == ATTACH_URETPROBE ||
	    attach_type == ATTACH_UPROBE_OVERRIDE) {
		return do_attach(
			addr, ebpf_callback_args{ .ebpf_cb = std::move(cb),
						  .attach_type = attach_type });
	}
	if (attach_type == ATTACH_UREPLACE) {
		return do_attach(
			addr, ebpf_callback_args{
				      .ebpf_cb = make_ureplace_callback(
					      std::move(cb)),
				      .attach_type = ATTACH_UPROBE_OVERRIDE });
	}
	SPDLOG_ERROR("Unsupported uprobe attach type: {}", attach_type);
	return -ENOTSUP;
}
} // namespace attach
} // namespace bpftime

#endif
