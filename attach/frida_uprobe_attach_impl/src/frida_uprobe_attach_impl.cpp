/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "frida_uprobe_attach_impl.hpp"
#include "frida_attach_utils.hpp"
#include <dlfcn.h>
#include <uprobe_attach_private_data.hpp>
#include <cerrno>
#include <new>
#include <spdlog/fmt/ranges.h>

using namespace bpftime::attach;
namespace fmt_lib = spdlog::fmt_lib;

static int report_failure(void *addr, unsigned kind, int err)
{
	static constexpr const char *names[] = { "uprobe", "uretprobe",
						 "uprobe_override" };
	if (err == -EEXIST) {
		SPDLOG_ERROR("Function {} already has a replacement", addr);
		return err;
	}
	if (err == -ENOMEM) {
		SPDLOG_ERROR(
			"Unable to create Frida listener for attach_type={} at function 0x{:x}",
			names[kind], (uintptr_t)addr);
		return err;
	}
	Dl_info info{};
	std::string target;
	if (dladdr(addr, &info)) {
		if (info.dli_fname)
			target = std::string("module=") + info.dli_fname;
		if (info.dli_sname) {
			target += target.empty() ? "symbol=" : ", symbol=";
			target += info.dli_sname;
			if (auto base = (uintptr_t)info.dli_saddr)
				target += fmt_lib::format(
					"+0x{:x}", (uintptr_t)addr - base);
		}
	}
	auto *bytes = static_cast<const uint8_t *>(addr);
	SPDLOG_ERROR(
		"{} failed for attach_type={} at function 0x{:x} (err={}, {}, {}, first_bytes={:02x}). "
		"Frida may reject very short functions or unsupported signatures; "
		"try compiling the target with -O0, adding __attribute__((noinline)), "
		"or attaching to a larger wrapper.",
		kind == FRIDA_OVERRIDE ? "gum_interceptor_replace" :
					 "gum_interceptor_attach",
		names[kind], (uintptr_t)addr, err, frida_error_name(err),
		target.empty() ? "symbol=<unresolved>" : target,
		fmt_lib::join(bytes, bytes + 8, " "));
	return -EINVAL;
}

template <class F>
int frida_attach_impl::attach_at(void *addr, int type, F &&cb)
{
	if (!addr) {
		SPDLOG_ERROR("Unable to attach uprobes to address 0");
		return -EINVAL;
	}
	if (type != ATTACH_UPROBE && type != ATTACH_URETPROBE &&
	    type != ATTACH_UPROBE_OVERRIDE)
		return -ENOTSUP;
	unsigned kind = type == ATTACH_UPROBE	 ? FRIDA_ENTER :
			type == ATTACH_URETPROBE ? FRIDA_LEAVE :
						   FRIDA_OVERRIDE;
	struct link : frida_callback {
		F fn;
	};
	auto *node = new (std::nothrow) link{ {}, std::move(cb) };
	if (!node)
		return -ENOMEM;
	node->kind = kind;
	node->destroy = [](frida_callback *p) {
		delete static_cast<link *>(p);
	};
	node->invoke = [](frida_callback *p, bpftime_pt_regs *regs) {
		auto &fn = static_cast<link *>(p)->fn;
		if constexpr (std::is_same_v<F, uprobe_callback>)
			fn(*regs);
		else {
			uint64_t ret = 0;
			fn(regs, sizeof(*regs), &ret);
		}
	};
	int err = frida_prepare(&manager, addr, node);
	if (!err)
		return frida_bind(&manager, node, allocate_id());
	delete node;
	return report_failure(addr, kind, err);
}

int frida_attach_impl::attach_at_with_ebpf_callback(void *addr,
						    ebpf_callback_args &&cb)
{
	return attach_at(addr, cb.attach_type, std::move(cb.ebpf_cb));
}

int frida_attach_impl::create_uprobe_at(void *addr, uprobe_callback &&cb)
{
	return attach_at(addr, ATTACH_UPROBE, std::move(cb));
}

int frida_attach_impl::create_uretprobe_at(void *addr, uretprobe_callback &&cb)
{
	return attach_at(addr, ATTACH_URETPROBE, std::move(cb));
}

int frida_attach_impl::create_uprobe_override_at(void *addr,
						 uprobe_override_callback &&cb)
{
	return attach_at(addr, ATTACH_UPROBE_OVERRIDE, std::move(cb));
}

int frida_attach_impl::detach_by_id(int id)
{
	int err = frida_detach_id(&manager, id);
	if (err)
		SPDLOG_ERROR("Unable to find attach id {}", id);
	return err;
}

int frida_attach_impl::create_attach_with_ebpf_callback(
	ebpf_run_callback &&cb, const attach_private_data &private_data,
	int attach_type)
{
	int err = 0;
	const auto *sub = check_uprobe_private_data(private_data, &err);
	if (!sub)
		return err;
	SPDLOG_DEBUG(
		"Attaching with ebpf callback, private data offset={:x}, module name={}",
		sub->addr, sub->module_name);
	return dispatch_uprobe_attach(
		std::bind_front(
			&frida_attach_impl::attach_at_with_ebpf_callback, this),
		(void *)(uintptr_t)sub->addr, std::move(cb), attach_type);
}
// Helper ids are shared in uprobe_attach_types.hpp.
void frida_attach_impl::register_custom_helpers(
	ebpf_helper_register_callback reg)
{
	reg(BPF_FUNC_get_func_arg, "bpf_get_func_arg", bpftime_get_func_arg);
	reg(BPF_FUNC_get_func_ret, "bpf_get_func_ret_id", bpftime_get_func_ret);
	reg(BPF_FUNC_get_retval, "bpf_get_retval", bpftime_get_retval);
}

void *frida_attach_impl::call_attach_specific_function(const std::string &name,
						       void *data)
{
	if (name != "generate_stack" || !data)
		return nullptr;
	auto *out = static_cast<stack_walk_data *>(data);
	out->count =
		frida_backtrace(manager.tracer, out->frames, out->max_frames);
	return out->count ? out : nullptr;
}

bool frida_attach_impl::is_module_mapped(const char *module_name) const
{
	// Linux uses the Frida-free dl_iterate_phdr()/maps lookup, Darwin the
	// gum/dyld definition from frida_attach_utils.cpp.
	return bpftime::attach::is_module_mapped(module_name);
}
