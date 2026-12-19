/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "frida_uprobe_attach_impl.hpp"
#include "frida-gum.h"
#include "frida_attach_utils.hpp"
#include "frida_internal_attach_entry.hpp"
#include "frida_attach_entry.hpp"
#include "spdlog/spdlog.h"
#include <uprobe_attach_private_data.hpp>
#include <cerrno>
#include <cstring>
#include <new>
#include <utility>
#include <variant>

using namespace bpftime::attach;

#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
thread_local std::optional<void *>
	bpftime::attach::current_thread_gum_cpu_context;

frida_attach_impl::~frida_attach_impl()
{
	// Internal entries detach the Gum hooks that call into user entries, so
	// they must go first.
	for (auto *entry : internal_slots)
		delete entry;
	for (auto *entry : attach_slots)
		delete entry;
	if (backtracer != nullptr)
		g_object_unref(backtracer);
	g_object_unref((GumInterceptor *)interceptor);
}

frida_attach_impl::frida_attach_impl(bool use_fuzzy_backtracer)
	: use_fuzzy_backtracer(use_fuzzy_backtracer)
{
	SPDLOG_DEBUG("Initializing frida attach manager");
	gum_init_embedded();
	interceptor = gum_interceptor_obtain();
	backtracer = use_fuzzy_backtracer ? gum_backtracer_make_fuzzy() :
					    gum_backtracer_make_accurate();
}

int frida_attach_impl::alloc_attach_slot() noexcept
{
	for (std::size_t i = 0; i < FRIDA_MAX_ATTACH_ENTRIES; i++) {
		if (attach_slots[i] == nullptr && internal_slots[i] == nullptr)
			return (int)i;
	}
	return -1;
}

frida_internal_attach_entry *
frida_attach_impl::find_internal_attach(void *func_addr) const noexcept
{
	for (auto *entry : internal_slots) {
		if (entry != nullptr && entry->function == func_addr)
			return entry;
	}
	return nullptr;
}

void frida_attach_impl::release_internal_slot(
	frida_internal_attach_entry *entry) noexcept
{
	for (std::size_t i = 0; i < FRIDA_MAX_ATTACH_ENTRIES; i++) {
		if (internal_slots[i] == entry) {
			internal_slots[i] = nullptr;
			break;
		}
	}
}

int frida_attach_impl::attach_at_with_ebpf_callback(void *func_addr,
						    ebpf_callback_args &&cb)
{
	return attach_at(func_addr, cb);
}

int frida_attach_impl::attach_at(void *func_addr,
				 uprobe_attach_entry_callback &&cb)
{
	if (func_addr == nullptr) {
		SPDLOG_ERROR("Unable to attach uprobes to address 0");
		return -EINVAL;
	}
	int current_attach_type;
	if (const auto *direct = std::get_if<callback_variant>(&cb)) {
		current_attach_type = from_cb_idx_to_attach_type(direct->index());
	} else if (const auto *args = std::get_if<ebpf_callback_args>(&cb)) {
		current_attach_type = args->attach_type;
	} else {
		return -EINVAL;
	}
	auto *inner_attach = find_internal_attach(func_addr);
	bool created_internal = false;
	if (inner_attach == nullptr) {
		// Run the failable Frida setup before the entry enters the
		// table, so a failed attach leaves no partially initialized
		// entry behind.
		auto *entry = new (std::nothrow) frida_internal_attach_entry(
			func_addr, (GumInterceptor *)interceptor);
		if (entry == nullptr)
			return -ENOMEM;
		if (int err = entry->init(current_attach_type); err < 0) {
			delete entry;
			return err;
		}
		int slot = alloc_attach_slot();
		if (slot < 0) {
			delete entry;
			SPDLOG_ERROR("Frida attach registry is full ({} entries)",
				     FRIDA_MAX_ATTACH_ENTRIES);
			return -ENOSPC;
		}
		internal_slots[slot] = entry;
		inner_attach = entry;
		created_internal = true;
		SPDLOG_DEBUG("Created frida attach entry for func addr {:x}",
			     (uintptr_t)func_addr);
	} else if (inner_attach->has_override()) {
		SPDLOG_ERROR(
			"Function {} was already attached with replace or filter, cannot attach anything else");
		return -EEXIST;
	}

	if (int err = inner_attach->ensure_listener(current_attach_type);
	    err < 0)
		return err;
	const int slot = alloc_attach_slot();
	if (slot < 0 ||
	    inner_attach->user_attach_count >= FRIDA_MAX_USER_ATTACHES_PER_FUNC) {
		SPDLOG_ERROR("Frida attach registry is full ({} entries)",
			     FRIDA_MAX_ATTACH_ENTRIES);
		if (created_internal) {
			release_internal_slot(inner_attach);
			delete inner_attach;
		}
		return -ENOSPC;
	}
	auto *entry = new (std::nothrow)
		frida_attach_entry(slot + 1, std::move(cb), func_addr);
	if (entry == nullptr) {
		if (created_internal) {
			release_internal_slot(inner_attach);
			delete inner_attach;
		}
		return -ENOMEM;
	}
	attach_slots[slot] = entry;
	inner_attach->user_attaches[inner_attach->user_attach_count++] = entry;
	entry->internal_attach = inner_attach;
	return slot + 1;
}

int frida_attach_impl::create_uprobe_at(void *func_addr, uprobe_callback cb)
{
	return attach_at(
		func_addr,
		callback_variant(std::in_place_index_t<ATTACH_UPROBE_INDEX>(),
				 cb));
}

int frida_attach_impl::create_uretprobe_at(void *func_addr,
					   uretprobe_callback cb)
{
	return attach_at(
		func_addr,
		callback_variant(std::in_place_index_t<ATTACH_URETPROBE_INDEX>(),
				 cb));
}

int frida_attach_impl::create_uprobe_override_at(
	void *func_addr, uprobe_override_callback cb)
{
	return attach_at(func_addr,
			 callback_variant(
				 std::in_place_index_t<
					 ATTACH_UPROBE_OVERRIDE_INDEX>(),
				 cb));
}

int frida_attach_impl::detach_by_id(int id)
{
	if (id < 1 || (std::size_t)id > FRIDA_MAX_ATTACH_ENTRIES ||
	    attach_slots[id - 1] == nullptr) {
		SPDLOG_ERROR("Unable to find attach id {}", id);
		return -ENOENT;
	}
	const int slot = id - 1;
	auto *entry = attach_slots[slot];
	auto *inner = entry->internal_attach;
	for (std::size_t i = 0; i < inner->user_attach_count; i++) {
		if (inner->user_attaches[i] == entry) {
			inner->user_attaches[i] =
				inner->user_attaches[inner->user_attach_count -
						     1];
			inner->user_attach_count--;
			break;
		}
	}
	delete entry;
	attach_slots[slot] = nullptr;
	if (inner->user_attach_count == 0) {
		release_internal_slot(inner);
		delete inner;
	}
	return 0;
}

int frida_attach_impl::detach_by_func_addr(const void *func)
{
	int internal_slot = -1;
	for (std::size_t i = 0; i < FRIDA_MAX_ATTACH_ENTRIES; i++) {
		if (internal_slots[i] != nullptr &&
		    internal_slots[i]->function == func) {
			internal_slot = (int)i;
			break;
		}
	}
	if (internal_slot < 0)
		return -ENOENT;
	auto *inner = internal_slots[internal_slot];
	for (std::size_t i = 0; i < inner->user_attach_count; i++) {
		auto *user_entry = inner->user_attaches[i];
		attach_slots[user_entry->self_id - 1] = nullptr;
		delete user_entry;
	}
	internal_slots[internal_slot] = nullptr;
	delete inner;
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

void *frida_attach_impl::call_attach_specific_function(const char *name,
						       void *data)
{
	SPDLOG_DEBUG("Calling frida attach impl specified feature: {}", name);
	if (std::strcmp(name, "generate_stack") == 0) {
		auto *out = static_cast<stack_walk_data *>(data);
		if (out == nullptr)
			return nullptr;
		out->count = 0;
		if (!current_thread_gum_cpu_context.has_value() ||
		    backtracer == nullptr) {
			// The caller may run outside a Frida hook: a syscall-trace
			// or tracepoint program gets a synthesized pt_regs and has
			// no Gum invocation to unwind. No frames is a normal
			// result for bpf_get_stack, not an error.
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
		out->count =
			std::min<size_t>(array.len, stack_walk_data::max_frames);
		for (size_t i = 0; i < out->count; i++) {
			out->frames[i] = (uint64_t)(uintptr_t)array.items[i];
		}
		if (out->count == 0) {
			SPDLOG_ERROR("Unable to get stack trace");
			return nullptr;
		}
		SPDLOG_DEBUG("Got {} stack traces", out->count);
		return out;
	}
	SPDLOG_ERROR("Invalid frida attach impl feature: {}", name);
	return nullptr;
}

bool frida_attach_impl::is_module_mapped(const char *module_name) const
{
	// Linux uses the Frida-free dl_iterate_phdr()/maps lookup, Darwin the
	// gum/dyld definition from frida_attach_utils.cpp.
	return bpftime::attach::is_module_mapped(module_name);
}
