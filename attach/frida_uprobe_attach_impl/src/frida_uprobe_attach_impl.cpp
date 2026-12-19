/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "frida_uprobe_attach_impl.hpp"
#include "frida-gum.h"
#include "frida_attach_private_data.hpp"
#include "frida_attach_utils.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#if __APPLE__
#include <mach-o/dyld.h>
#else
#include <link.h>
#include <sys/stat.h>
#endif
#include <memory>
#include <string>
#include <typeinfo>
#include <utility>
#include <unistd.h>
#include "frida_internal_attach_entry.hpp"
#include "frida_attach_entry.hpp"
#include <variant>
#include <vector>

using namespace bpftime::attach;

#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
thread_local std::optional<void *>
	bpftime::attach::current_thread_gum_cpu_context;

frida_attach_impl::~frida_attach_impl()
{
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
int frida_attach_impl::attach_at_with_ebpf_callback(void *func_addr,
						    ebpf_callback_args &&cb)
{
	return attach_at(func_addr, cb);
}
int frida_attach_impl::attach_at(void *func_addr,
				 frida_attach_entry_callback &&cb)
{
	if (func_addr == nullptr) {
		SPDLOG_ERROR("Unable to attach uprobes to address 0");
		return -EINVAL;
	}
	auto itr = internal_attaches.find(func_addr);
	int current_attach_type;
	if (const auto *direct = std::get_if<callback_variant>(&cb)) {
		current_attach_type =
			from_cb_idx_to_attach_type(direct->index());
	} else if (const auto *args =
		   std::get_if<ebpf_callback_args>(&cb)) {
		current_attach_type = args->attach_type;
	} else {
		return -EINVAL;
	}
	if (itr == internal_attaches.end()) {
		// Run the failable Frida setup before the entry enters the
		// map, so a failed attach leaves no partially initialized
		// entry behind.
		auto entry = std::make_unique<frida_internal_attach_entry>(
			func_addr, (GumInterceptor *)interceptor);
		if (int err = entry->init(current_attach_type); err < 0)
			return err;
		itr = internal_attaches.emplace(func_addr, std::move(entry))
			      .first;
		SPDLOG_DEBUG("Created frida attach entry for func addr {:x}",
			     (uintptr_t)func_addr);
	} else if (itr->second->has_override()) {
		SPDLOG_ERROR(
			"Function {} was already attached with replace or filter, cannot attach anything else");
		return -EEXIST;
	}

	auto &inner_attach = itr->second;
	if (int err = inner_attach->ensure_listener(current_attach_type);
	    err < 0)
		return err;
	int used_id = this->allocate_id();
	frida_attach_entry ent(used_id, std::move(cb), func_addr);
	int result = ent.self_id;
	auto inserted_attach_entry =
		this->attaches
			.emplace(ent.self_id,
				 std::make_unique<frida_attach_entry>(
					 std::move(ent)))
			.first;
	inner_attach->user_attaches.push_back(
		inserted_attach_entry->second.get());
	inserted_attach_entry->second->internal_attach = inner_attach.get();
	return result;
}

int frida_attach_impl::create_uprobe_at(void *func_addr, uprobe_callback &&cb)
{
	return attach_at(
		func_addr,
		callback_variant(std::in_place_index_t<ATTACH_UPROBE_INDEX>(),
				 cb));
}

int frida_attach_impl::create_uretprobe_at(void *func_addr,
					   uretprobe_callback &&cb)
{
	return attach_at(
		func_addr,
		callback_variant(
			std::in_place_index_t<ATTACH_URETPROBE_INDEX>(), cb));
}

int frida_attach_impl::create_uprobe_override_at(void *func_addr,
						 uprobe_override_callback &&cb)
{
	return attach_at(
		func_addr,
		callback_variant(
			std::in_place_index_t<ATTACH_UPROBE_OVERRIDE_INDEX>(),
			cb));
}

int frida_attach_impl::detach_by_id(int id)
{
	void *drop_func_addr = nullptr;
	if (auto itr = attaches.find(id); itr != attaches.end()) {
		auto p = itr->second->internal_attach;

		auto &user_attaches = p->user_attaches;
		auto tail =
			std::remove_if(user_attaches.begin(),
				       user_attaches.end(),
				       [&](const auto &v) -> bool {
					       return v == itr->second.get();
				       });
		user_attaches.resize(tail - user_attaches.begin());
		attaches.erase(itr);
		if (p->user_attaches.empty()) {
			drop_func_addr = p->function;
		}
	} else {
		SPDLOG_ERROR("Unable to find attach id {}", id);
		return -ENOENT;
	}
	if (drop_func_addr)
		internal_attaches.erase(drop_func_addr);
	return 0;
}
int frida_attach_impl::detach_by_func_addr(const void *func)
{
	if (auto itr = internal_attaches.find((void *)func);
	    itr != internal_attaches.end()) {
		auto uattaches = itr->second->user_attaches;
		for (auto attach_entry : uattaches) {
			attaches.erase(attach_entry->self_id);
		}
		internal_attaches.erase(itr);
		return 0;
	} else {
		return -ENOENT;
	}
}

extern "C" uint64_t bpftime_set_retval(uint64_t value) noexcept;
int frida_attach_impl::create_attach_with_ebpf_callback(
	ebpf_run_callback &&cb, const attach_private_data &private_data,
	int attach_type)
{
	SPDLOG_DEBUG("Attaching with private_data type {}",
		     typeid(private_data).name());
	const auto *sub =
		dynamic_cast<const frida_attach_private_data *>(&private_data);
	if (sub == nullptr) {
		SPDLOG_ERROR(
			"Frida attach manager expected a private data of type frida_attach_private_data, got {}",
			typeid(private_data).name());
		return -EINVAL;
	}
	SPDLOG_DEBUG(
		"Attaching with ebpf callback, private data offset={:x}, module name={}",
		sub->addr, sub->module_name);
	// Check if module path exists in the current process's map
	// Only check if the module_name is not empty. If it's empty, it
	// means we won't rely on module_name
	if (!sub->module_name.empty()) {
		bool ok = false;
#if __APPLE__
		// Darwin has no /proc/self/maps; dyld owns the loaded
		// image list. Match by exact path or same filesystem
		// object (symlinks such as /tmp -> /private/tmp).
		const uint32_t img_cnt = _dyld_image_count();
		for (uint32_t i = 0; i < img_cnt; ++i) {
			const char *img = _dyld_get_image_name(i);
			if (!img)
				continue;
			std::error_code ec;
			if (sub->module_name == img ||
			    (std::filesystem::exists(img, ec) &&
			     std::filesystem::equivalent(
				     sub->module_name, img, ec))) {
				ok = true;
				break;
			}
		}
#else
		std::ifstream ifs("/proc/self/maps");
		std::string line;
		while (ifs) {
			std::getline(ifs, line);
			SPDLOG_DEBUG("Checking map line {}", line);
			char *module_path;
			if (sscanf(line.c_str(), "%*s%*s%*s%*s%*s%ms",
				   &module_path) == 1) {
				std::string curr_module(module_path);
				free(module_path);
				SPDLOG_DEBUG("Checking {}",
					     curr_module);
				std::error_code ec;
				if (std::filesystem::exists(curr_module, ec) &&
				    !ec) {
					bool matched =
						std::filesystem::equivalent(
							sub->module_name,
							curr_module, ec) &&
						!ec;
					SPDLOG_DEBUG(
						"Checked {}, matched={}",
						curr_module, matched);
					if (matched) {
						ok = true;
						break;
					}
				} else {
					SPDLOG_DEBUG(
						"{} doesn't exist, skipped",
						curr_module);
				}
			}
		}
#endif
		if (!ok) {
			SPDLOG_INFO(
				"Unable to attach: module name {} doesn't exist in current process's memory maps",
				sub->module_name);
			return -EINVAL;
		}
	}
	ebpf_callback_args args{ .ebpf_cb = cb,
				 .attach_type = attach_type };
	if (attach_type == ATTACH_UPROBE ||
	    attach_type == ATTACH_URETPROBE ||
	    attach_type == ATTACH_UPROBE_OVERRIDE) {
		return attach_at_with_ebpf_callback(
			(void *)(uintptr_t)sub->addr, std::move(args));
	} else if (attach_type == ATTACH_UREPLACE) {
		return attach_at_with_ebpf_callback(
			(void *)(uintptr_t)sub->addr,
			ebpf_callback_args{
				.ebpf_cb = [=](void *memory,
					       size_t memory_size,
					       uint64_t *return_value)
					-> int {
					if (int err = cb(memory,
							 memory_size,
							 return_value);
					    err < 0) {
						SPDLOG_ERROR(
							"Failed to run ebpf callback at frida attach manager for attach type {}, err={}",
							attach_type,
							err);
						return err;
					} else {
						SPDLOG_DEBUG(
							"Override return value in ureplace: {}",
							*return_value);
						bpftime_set_retval(
							*return_value);
						return err;
					}
				},
				.attach_type =
					ATTACH_UPROBE_OVERRIDE });

	} else {
		SPDLOG_ERROR(
			"Unsupported attach type by frida attach manager: {}",
			attach_type);
		return -ENOTSUP;
	}
}
static constexpr int BPF_FUNC_get_func_arg = 183;
static constexpr int BPF_FUNC_get_func_ret = 184;
static constexpr int BPF_FUNC_get_retval = 186;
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

void *frida_attach_impl::call_attach_specific_function(const std::string& name,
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
	} else {
		SPDLOG_ERROR("Invalid frida attach impl feature: {}", name);
		return nullptr;
	}
}

#if !__APPLE__
namespace {
// In-memory module lookup through one dl_iterate_phdr walk: no
// /proc/self/maps reads or GLib allocations. Matches basename first,
// then (st_dev, st_ino) so a DSO loaded through a symlink is still found.
struct module_match_ctx {
	const char *base_name;
	bool have_stat;
	dev_t dev;
	ino_t ino;
	bool found;
};
int match_loaded_module(struct dl_phdr_info *info, size_t, void *data)
{
	auto *c = static_cast<module_match_ctx *>(data);
	const char *name = info->dlpi_name;
	if (!name || name[0] == '\0')
		return 0;
	const char *slash = std::strrchr(name, '/');
	const char *base = slash ? slash + 1 : name;
	if (std::strcmp(base, c->base_name) == 0) {
		c->found = true;
		return 1;
	}
	if (c->have_stat) {
		struct stat sb;
		if (stat(name, &sb) == 0 && sb.st_dev == c->dev &&
		    sb.st_ino == c->ino) {
			c->found = true;
			return 1;
		}
	}
	return 0;
}
} // namespace
#endif

bool frida_attach_impl::is_module_mapped(const char *module_name) const
{
#if __APPLE__
	(void)module_name;
	return true;
#else
	if (!module_name || module_name[0] == '\0')
		return true;
	const char *slash = std::strrchr(module_name, '/');
	const char *base = slash ? slash + 1 : module_name;
	if (base[0] == '\0')
		return true;
	module_match_ctx c{ base, false, 0, 0, false };
	struct stat target_stat;
	if (stat(module_name, &target_stat) == 0) {
		c.have_stat = true;
		c.dev = target_stat.st_dev;
		c.ino = target_stat.st_ino;
	}
	dl_iterate_phdr(match_loaded_module, &c);
	return c.found;
#endif
}
