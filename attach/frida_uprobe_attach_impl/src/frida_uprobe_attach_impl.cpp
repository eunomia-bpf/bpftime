/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "frida_uprobe_attach_impl.hpp"
#include "frida_attach_utils.hpp"
#include "frida_internal_attach_entry.hpp"
#include <uprobe_attach_private_data.hpp>
#include <algorithm>
#include <cerrno>
#include <utility>

using namespace bpftime::attach;

#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
thread_local std::optional<void *>
	bpftime::attach::current_thread_gum_cpu_context;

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

	auto it = targets.find(func_addr);
	if (it == targets.end()) {
		auto entry = std::make_unique<target>();
		entry->gum.interceptor =
			static_cast<GumInterceptor *>(interceptor);
		entry->gum.function = func_addr;
		// Publish a new target only after Gum setup succeeds.
		if (int err = entry->install(type); err < 0)
			return err;
		it = targets.emplace(func_addr, std::move(entry)).first;
	} else if (int err = it->second->install(type); err < 0) {
		return err;
	}

	auto *entry = it->second.get();
	int id = allocate_id();
	auto pos = attaches.emplace(id, attachment{ id, type, entry,
						    std::move(cb) });
	entry->callbacks.push_back(&pos.first->second);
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
	std::erase(entry->callbacks, &it->second);
	if (entry->callbacks.empty())
		targets.erase(entry->gum.function);
	attaches.erase(it);
	return 0;
}

int frida_attach_impl::detach_by_func_addr(const void *func)
{
	auto it = targets.find(const_cast<void *>(func));
	if (it == targets.end())
		return -ENOENT;
	auto callbacks = std::move(it->second->callbacks);
	targets.erase(it);
	for (auto *attach : callbacks)
		attaches.erase(attach->id);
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
	SPDLOG_DEBUG("Calling frida attach impl specified feature: {}", name);
	if (name == "generate_stack") {
		auto *out = static_cast<stack_walk_data *>(data);
		if (out == nullptr)
			return nullptr;
		out->count = 0;
		if (!current_thread_gum_cpu_context.has_value() ||
		    backtracer == nullptr) {
			// The caller may run outside a Frida hook: a
			// syscall-trace or tracepoint program gets a
			// synthesized pt_regs and has no Gum invocation to
			// unwind. No frames is a normal result for
			// bpf_get_stack, not an error.
			SPDLOG_DEBUG("There is no frida hook running");
			return nullptr;
		}
		SPDLOG_DEBUG("Getting stack trace...");

		struct {
			guint len;
			GumReturnAddress items[127];
		} array;
		array.len = 0;
		gum_backtracer_generate(
			static_cast<GumBacktracer *>(backtracer),
			(GumCpuContext *)*current_thread_gum_cpu_context,
			(GumReturnAddressArray *)&array);
		out->count = std::min<size_t>(array.len,
					      stack_walk_data::max_frames);
		for (size_t i = 0; i < out->count; i++) {
			out->frames[i] = (uint64_t)(uintptr_t)array.items[i];
		}
		if (out->count == 0) {
			SPDLOG_ERROR("Unable to get stack trace");
			return nullptr;
		}
		SPDLOG_DEBUG("Got {} stack traces", out->count);
		return out;
	} else {
		SPDLOG_ERROR("Invalid frida attach impl feature: {}", name);
		return nullptr;
	}
}

bool frida_attach_impl::is_module_mapped(const char *module_name) const
{
	// Linux uses the Frida-free dl_iterate_phdr()/maps lookup, Darwin the
	// gum/dyld definition from frida_attach_utils.cpp.
	return bpftime::attach::is_module_mapped(module_name);
}
