/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "frida_uprobe_attach_impl.hpp"
#include "frida-gum.h"
#include "frida_attach_private_data.hpp"
#include "frida_attach_utils.hpp"
#include "frida_internal_attach_entry.hpp"
#include "frida_attach_entry.hpp"
#include "spdlog/spdlog.h"
#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#ifdef __linux__
#include <link.h>
#include <sys/stat.h>
#endif
#if __APPLE__
#include <mach-o/dyld.h>
#include <filesystem>
#endif
#include <type_traits>
#include <unistd.h>
#include <variant>

using namespace bpftime::attach;

#if defined(__linux__) && !defined(__CUDACC__)
__attribute__((tls_model("initial-exec")))
#endif
thread_local std::optional<void *>
	bpftime::attach::current_thread_gum_cpu_context;

frida_attach_impl::~frida_attach_impl()
{
	for (auto *entry : attach_slots)
		delete entry;
	for (auto *entry : internal_slots)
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

int frida_attach_impl::alloc_attach_slot()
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
			SPDLOG_ERROR(
				"Frida attach registry is full ({} entries)",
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
	int slot = alloc_attach_slot();
	if (slot < 0 ||
	    inner_attach->user_attach_count >=
		    FRIDA_MAX_USER_ATTACHES_PER_FUNC) {
		SPDLOG_ERROR("Frida attach registry is full ({} entries)",
			     FRIDA_MAX_ATTACH_ENTRIES);
		if (created_internal) {
			for (std::size_t i = 0; i < FRIDA_MAX_ATTACH_ENTRIES;
			     i++) {
				if (internal_slots[i] == inner_attach) {
					internal_slots[i] = nullptr;
					break;
				}
			}
			delete inner_attach;
		}
		return -ENOSPC;
	}
	int used_id = slot + 1;
	auto *entry = new (std::nothrow)
		frida_attach_entry(used_id, std::move(cb), func_addr);
	if (entry == nullptr) {
		if (created_internal) {
			for (std::size_t i = 0; i < FRIDA_MAX_ATTACH_ENTRIES;
			     i++) {
				if (internal_slots[i] == inner_attach) {
					internal_slots[i] = nullptr;
					break;
				}
			}
			delete inner_attach;
		}
		return -ENOMEM;
	}
	attach_slots[slot] = entry;
	inner_attach->user_attaches[inner_attach->user_attach_count++] = entry;
	entry->internal_attach = inner_attach;
	return used_id;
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
		callback_variant(
			std::in_place_index_t<ATTACH_URETPROBE_INDEX>(), cb));
}

int frida_attach_impl::create_uprobe_override_at(void *func_addr,
						 uprobe_override_callback cb)
{
	return attach_at(
		func_addr,
		callback_variant(
			std::in_place_index_t<ATTACH_UPROBE_OVERRIDE_INDEX>(),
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
		for (std::size_t i = 0; i < FRIDA_MAX_ATTACH_ENTRIES; i++) {
			if (internal_slots[i] == inner) {
				internal_slots[i] = nullptr;
				break;
			}
		}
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

extern "C" uint64_t bpftime_set_retval(uint64_t value) noexcept;
int frida_attach_impl::create_attach_with_ebpf_callback(
	ebpf_run_callback &&cb, const attach_private_data &private_data,
	int attach_type)
{
	const auto *sub = (private_data.private_data_kind() ==
			   FRIDA_ATTACH_PRIVATE_DATA_KIND) ?
		      static_cast<const frida_attach_private_data *>(
			      &private_data) :
		      nullptr;
	if (sub == nullptr) {
		SPDLOG_ERROR(
			"Frida attach manager expected a private data of type frida_attach_private_data");
		return -EINVAL;
	}
	SPDLOG_DEBUG(
		"Attaching with ebpf callback, private data offset={:x}, module name={}",
		sub->addr, sub->module_name);
	// Check if module path exists in the current process's map
	// Only check if the module_name is not empty. If it's empty, it
	// means we won't rely on module_name
	if (sub->module_name[0] != '\0') {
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
			if (std::strcmp(sub->module_name, img) == 0 ||
			    (std::filesystem::exists(img, ec) &&
			     std::filesystem::equivalent(
				     sub->module_name, img, ec))) {
				ok = true;
				break;
			}
		}
#else
		FILE *maps = std::fopen("/proc/self/maps", "re");
		if (maps != nullptr) {
			char line[FRIDA_MAX_MODULE_PATH * 2];
			while (std::fgets(line, sizeof(line), maps) !=
			       nullptr) {
				SPDLOG_DEBUG("Checking map line {}", line);
				// The mapping path is the sixth whitespace
				// separated field of a maps line. Parse its
				// offset in place; map paths with spaces are
				// escaped by the kernel, so the field is
				// space-free.
				int path_pos = 0;
				if (std::sscanf(line,
						"%*s %*s %*s %*s %*s %n",
						&path_pos) != 0 ||
				    path_pos == 0)
					continue;
				char *curr_module = line + path_pos;
				if (char *nl = std::strchr(curr_module, '\n');
				    nl != nullptr)
					*nl = '\0';
				SPDLOG_DEBUG("Checking {}", curr_module);
				struct stat module_stat;
				if (stat(curr_module, &module_stat) != 0) {
					SPDLOG_DEBUG(
						"{} doesn't exist, skipped",
						curr_module);
					continue;
				}
				struct stat target_stat;
				if (stat(sub->module_name, &target_stat) ==
					    0 &&
				    module_stat.st_dev ==
					    target_stat.st_dev &&
				    module_stat.st_ino == target_stat.st_ino) {
					ok = true;
					break;
				}
			}
			std::fclose(maps);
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
	} else {
		SPDLOG_ERROR("Invalid frida attach impl feature: {}", name);
		return nullptr;
	}
}

bool frida_attach_impl::is_module_mapped(const char *module_name) const
{
#if __APPLE__
	(void)module_name;
	return true;
#else
	if (get_module_base_addr(module_name) != nullptr)
		return true;
	if (!module_name || !*module_name)
		return false;
	// Frida 17 only matches the exact path used at dlopen(). When a DSO was
	// loaded through a symlink, match the requested path by (st_dev, st_ino).
	bool found = false;
	struct stat target;
	if (stat(module_name, &target) == 0) {
		struct match_ctx {
			dev_t dev;
			ino_t ino;
			bool found;
		} ctx{ target.st_dev, target.st_ino, false };
		dl_iterate_phdr(
			[](struct dl_phdr_info *info, size_t, void *data) {
				auto *match = static_cast<match_ctx *>(data);
				struct stat sb;
				if (info->dlpi_name && *info->dlpi_name &&
				    stat(info->dlpi_name, &sb) == 0 &&
				    sb.st_dev == match->dev &&
				    sb.st_ino == match->ino) {
					match->found = true;
					return 1;
				}
				return 0;
			},
			&ctx);
		found = ctx.found;
	}
	return found;
#endif
}
