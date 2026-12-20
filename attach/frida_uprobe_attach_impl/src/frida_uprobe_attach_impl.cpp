/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "frida_uprobe_attach_impl.hpp"
#include "frida_attach_utils.hpp"
#include "frida_entry.h"
#include <dlfcn.h>
#include <uprobe_attach_private_data.hpp>
#include <cerrno>
#include <utility>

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

void report_failure(void *function, int type, int err)
{
	Dl_info info{};
	std::string target;
	if (dladdr(function, &info)) {
		if (info.dli_fname)
			target = fmt_lib::format("module={}", info.dli_fname);
		if (info.dli_sname) {
			if (!target.empty())
				target += ", ";
			target += fmt_lib::format("symbol={}", info.dli_sname);
			if (info.dli_saddr)
				target += fmt_lib::format(
					"+0x{:x}",
					(uintptr_t)function -
						(uintptr_t)info.dli_saddr);
		}
	}
	auto *bytes = static_cast<const uint8_t *>(function);
	std::string rendered;
	for (int i = 0; i < 8; ++i)
		rendered += fmt_lib::format("{}{:02x}", i ? " " : "", bytes[i]);
	SPDLOG_ERROR(
		"{} failed for attach_type={} at function 0x{:x} (err={}, {}, {}, first_bytes={}). "
		"Frida may reject very short functions or unsupported signatures; "
		"try compiling the target with -O0, adding __attribute__((noinline)), "
		"or attaching to a larger wrapper.",
		type == ATTACH_UPROBE_OVERRIDE ? "gum_interceptor_replace" :
						 "gum_interceptor_attach",
		attach_type_to_string(type), (uintptr_t)function, err,
		gum_attach_return_to_string(err),
		target.empty() ? "symbol=<unresolved>" : target, rendered);
}
} // namespace

struct frida_attach_impl::target : frida_entry {
	~target()
	{
		frida_detach(this);
	}
};

struct frida_attach_impl::attachment : frida_callback {
	target *owner;
	frida_callback **head;
	callback fn;
};

frida_attach_impl::~frida_attach_impl()
{
	targets.clear();
	if (backtracer != nullptr)
		g_object_unref(backtracer);
	g_object_unref((GumInterceptor *)interceptor);
}

frida_attach_impl::frida_attach_impl(bool use_fuzzy_backtracer)
{
	SPDLOG_DEBUG("Initializing frida attach manager");
	gum_init_embedded();
	interceptor = gum_interceptor_obtain();
	backtracer = use_fuzzy_backtracer ? gum_backtracer_make_fuzzy() :
					    gum_backtracer_make_accurate();
}

int frida_attach_impl::attach_at(void *func_addr, int type, callback &&cb)
{
	if (!func_addr) {
		SPDLOG_ERROR("Unable to attach uprobes to address 0");
		return -EINVAL;
	}

	if (type != ATTACH_UPROBE && type != ATTACH_URETPROBE &&
	    type != ATTACH_UPROBE_OVERRIDE)
		return -ENOTSUP;
	auto [it, fresh] = targets.try_emplace(func_addr);
	auto *entry = &it->second;
	if (fresh) {
		entry->interceptor = static_cast<GumInterceptor *>(interceptor);
		entry->function = func_addr;
	}
	if (entry->override_cb) {
		SPDLOG_ERROR("Function {} already has a replacement",
			     func_addr);
		return -EEXIST;
	}
	bool leave = type == ATTACH_URETPROBE;
	auto **head = leave ? &entry->leave : &entry->enter;
	int err = 0;
	if (type == ATTACH_UPROBE_OVERRIDE) {
		head = &entry->override_cb;
		if (fresh)
			err = frida_replace(entry);
	} else {
		err = frida_listen(entry, leave);
	}
	if (err < 0) {
		if (fresh)
			targets.erase(func_addr);
		if (err == -ENOMEM) {
			SPDLOG_ERROR(
				"Unable to create Frida listener for attach_type={} at function 0x{:x}",
				attach_type_to_string(type),
				(uintptr_t)func_addr);
			return err;
		}
		report_failure(func_addr, type, err);
		return -EINVAL;
	}

	int id = allocate_id();
	// Map nodes stay put across rehashes. Bind each callable once, in
	// registration order, so dispatch needs no type or variant checks.
	auto &link = attaches[id];
	link.id = id;
	link.owner = entry;
	link.head = head;
	link.fn = std::move(cb);
	if (auto *probe = std::get_if<uprobe_callback>(&link.fn)) {
		link.data = probe;
		link.invoke = [](void *fn, bpftime_pt_regs *regs) {
			(*static_cast<uprobe_callback *>(fn))(*regs);
		};
	} else {
		link.data = std::get_if<ebpf_run_callback>(&link.fn);
		link.invoke = [](void *fn, bpftime_pt_regs *regs) {
			uint64_t ret = 0;
			(*static_cast<ebpf_run_callback *>(fn))(
				regs, sizeof(*regs), &ret);
		};
	}
	while (*head)
		head = &(*head)->next;
	*head = &link;
	return id;
}

int frida_attach_impl::attach_at_with_ebpf_callback(void *func_addr,
						    ebpf_callback_args &&cb)
{
	return attach_at(func_addr, cb.attach_type, std::move(cb.ebpf_cb));
}

int frida_attach_impl::create_uprobe_at(void *func_addr, uprobe_callback &&cb)
{
	return attach_at(func_addr, ATTACH_UPROBE, std::move(cb));
}

int frida_attach_impl::create_uretprobe_at(void *func_addr,
					   uretprobe_callback &&cb)
{
	return attach_at(func_addr, ATTACH_URETPROBE, std::move(cb));
}

int frida_attach_impl::create_uprobe_override_at(void *func_addr,
						 uprobe_override_callback &&cb)
{
	return attach_at(func_addr, ATTACH_UPROBE_OVERRIDE, std::move(cb));
}

int frida_attach_impl::detach_by_id(int id)
{
	auto it = attaches.find(id);
	if (it == attaches.end()) {
		SPDLOG_ERROR("Unable to find attach id {}", id);
		return -ENOENT;
	}
	auto *entry = it->second.owner;
	auto **pos = it->second.head;
	while (*pos != &it->second)
		pos = &(*pos)->next;
	*pos = it->second.next;
	if (!entry->enter && !entry->leave && !entry->override_cb)
		targets.erase(entry->function);
	attaches.erase(it);
	return 0;
}

int frida_attach_impl::detach_by_func_addr(const void *func)
{
	auto it = targets.find(const_cast<void *>(func));
	if (it == targets.end())
		return -ENOENT;
	auto &entry = it->second;
	auto lists = { entry.enter, entry.leave, entry.override_cb };
	targets.erase(it);
	for (auto *node : lists) {
		while (node) {
			int id = node->id;
			node = node->next;
			attaches.erase(id);
		}
	}
	return 0;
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
		[this](void *addr, ebpf_callback_args &&args) {
			return attach_at_with_ebpf_callback(addr,
							    std::move(args));
		},
		(void *)(uintptr_t)sub->addr, std::move(cb), attach_type);
}
// Helper ids are shared in uprobe_attach_types.hpp.
void frida_attach_impl::register_custom_helpers(
	ebpf_helper_register_callback register_callback)
{
	register_callback(BPF_FUNC_get_func_arg, "bpf_get_func_arg",
			  bpftime_get_func_arg);
	register_callback(BPF_FUNC_get_func_ret, "bpf_get_func_ret_id",
			  bpftime_get_func_ret);
	register_callback(BPF_FUNC_get_retval, "bpf_get_retval",
			  bpftime_get_retval);
}

void *frida_attach_impl::call_attach_specific_function(const std::string &name,
						       void *data)
{
	if (name != "generate_stack" || !data)
		return nullptr;
	auto *out = static_cast<stack_walk_data *>(data);
	out->count = frida_backtrace(static_cast<GumBacktracer *>(backtracer),
				     out->frames, stack_walk_data::max_frames);
	return out->count ? out : nullptr;
}

bool frida_attach_impl::is_module_mapped(const char *module_name) const
{
	// Linux uses the Frida-free dl_iterate_phdr()/maps lookup, Darwin the
	// gum/dyld definition from frida_attach_utils.cpp.
	return bpftime::attach::is_module_mapped(module_name);
}
