#include "frida_attach_utils.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include "proc_maps_utils.hpp"
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <spdlog/spdlog.h>
#include <frida-gum.h>
namespace bpftime
{
namespace attach
{
namespace
{
// Copy the executable path into a fixed caller buffer.
int read_executable_path(char *out, std::size_t out_size) noexcept
{
	auto path = proc_maps::get_executable_path();
	if (path.size() + 1 > out_size)
		return -ENAMETOOLONG;
	std::memcpy(out, path.c_str(), path.size() + 1);
	return 0;
}
} // namespace

int resolve_mapped_module_path(const std::string_view &module_name, char *out,
			       std::size_t out_size)
{
	auto resolved = proc_maps::resolve_mapped_module_path(module_name);
	if (!resolved)
		return -ENOENT;
	if (resolved->size() + 1 > out_size)
		return -ENAMETOOLONG;
	std::memcpy(out, resolved->c_str(), resolved->size() + 1);
	return 0;
}

void *
resolve_function_addr_by_module_offset(const std::string_view &module_name,
				       uintptr_t func_offset)
{
	char exec_path[FRIDA_MAX_MODULE_PATH];
	if (read_executable_path(exec_path, sizeof(exec_path)) != 0)
		return nullptr;
	std::error_code ec;
	// Resolve the executable alias the same way for the base and its VMAs.
	const bool is_main_exec =
		module_name.empty() ||
		std::filesystem::equivalent(module_name, exec_path, ec);
	char module_storage[FRIDA_MAX_MODULE_PATH];
	const char *target_path = exec_path;
	if (!is_main_exec) {
		if (module_name.size() + 1 > sizeof(module_storage))
			return nullptr;
		std::memcpy(module_storage, module_name.data(),
			    module_name.size());
		module_storage[module_name.size()] = '\0';
		target_path = module_storage;
	}
#if __linux__
	if (void *vma_addr = proc_maps::resolve_exec_vma_by_file_offset(
		    target_path, func_offset)) {
		return vma_addr;
	}
#endif
	void *module_base_addr = get_module_base_addr(target_path);
	if (!module_base_addr) {
		// It's not a bug, it might be attach to a unrelated process
		// when using the LD_PRELOAD
		SPDLOG_INFO("Failed to find module base address for {}",
			    module_name);
		return nullptr;
	}

	// Reject both integer overflow and unmapped gaps. Missing mappings fail
	// closed: an unchecked address must never reach Frida's trampoline writer.
	const auto base = reinterpret_cast<uintptr_t>(module_base_addr);
	if (func_offset > UINTPTR_MAX - base ||
	    !module_contains_address(target_path, base + func_offset)) {
		SPDLOG_ERROR("Module offset 0x{:x} is not mapped in {}",
			     func_offset, module_name);
		return nullptr;
	}
	return reinterpret_cast<void *>(base + func_offset);
}

void *find_function_addr_by_name(const char *name)
{
	if (auto ptr = gum_find_function(name); ptr)
		return ptr;
	if (auto ptr = (void *)(uintptr_t)gum_module_find_global_export_by_name(
		    name);
	    ptr)
		return ptr;
	return nullptr;
}

void *get_module_base_addr(const char *module_name)
{
	char exec_storage[FRIDA_MAX_MODULE_PATH];
	// Frida 17's gum_process_find_module_by_name() has no empty-string
	// alias for the main program on either Linux or Darwin, so resolve it
	// explicitly.
	if (!module_name || module_name[0] == '\0') {
		if (read_executable_path(exec_storage, sizeof(exec_storage)) !=
		    0)
			return nullptr;
		module_name = exec_storage;
	}
#if __APPLE__
	GumModule *module = gum_module_load(module_name, nullptr);
	if (!module) {
		module = gum_process_find_module_by_name(module_name);
	}
#else
	// On Linux gum_module_load() calls dlopen(); only inspect mapped DSOs.
	GumModule *module = gum_process_find_module_by_name(module_name);
#endif
	if (!module) {
		return nullptr;
	}
	const auto *range = gum_module_get_range(module);
	void *base = range ? (void *)(uintptr_t)range->base_address : nullptr;
	g_object_unref(module);
	return base;
}

namespace
{
struct ExtentAccumulator {
	uintptr_t begin = UINTPTR_MAX;
	uintptr_t end = 0;
};

gboolean accumulate_range(const GumRangeDetails *details, gpointer user_data)
{
	auto *acc = static_cast<ExtentAccumulator *>(user_data);
	const auto base = (uintptr_t)details->range->base_address;
	const auto range_end = base + (uintptr_t)details->range->size;
	if (base < acc->begin)
		acc->begin = base;
	if (range_end > acc->end)
		acc->end = range_end;
	return TRUE;
}

struct AddressLookup {
	uintptr_t address;
	bool found = false;
};

gboolean find_mapped_address(const GumRangeDetails *details, gpointer user_data)
{
	auto *lookup = static_cast<AddressLookup *>(user_data);
	const auto start = (uintptr_t)details->range->base_address;
	if (lookup->address >= start &&
	    lookup->address - start < (uintptr_t)details->range->size) {
		lookup->found = true;
		return FALSE;
	}
	return TRUE;
}

} // namespace

// gum's module lookup matches a full path for the base address but, for range
// enumeration, only the executable name (the basename) is matched; a full path
// yields zero ranges. Try the given name and then the basename so a path from
// an attach spec still resolves.
static GumModule *
find_module_for_range_enumeration(std::string_view module_name)
{
	char name[FRIDA_MAX_MODULE_PATH];
	// Frida 17's gum_process_find_module_by_name() has no empty-string
	// alias for the main program on either Linux or Darwin, so resolve it
	// explicitly.
	if (module_name.empty()) {
		if (read_executable_path(name, sizeof(name)) != 0)
			return nullptr;
	} else {
		if (module_name.size() + 1 > sizeof(name))
			return nullptr;
		std::memcpy(name, module_name.data(), module_name.size());
		name[module_name.size()] = '\0';
	}
	GumModule *module = gum_process_find_module_by_name(name);
	if (!module) {
		if (const char *slash = std::strrchr(name, '/');
		    slash != nullptr && slash[1] != '\0') {
			module = gum_process_find_module_by_name(slash + 1);
		}
	}
	return module;
}

bool module_contains_address(std::string_view module_name, uintptr_t address)
{
	AddressLookup lookup{address};
	GumModule *module = find_module_for_range_enumeration(module_name);
	if (!module)
		return false;

	gum_module_enumerate_ranges(module, GUM_PAGE_READ,
				    find_mapped_address, &lookup);
	g_object_unref(module);
	return lookup.found;
}

// Returns the span covering the module's mapped ranges (possibly with gaps),
// or 0 when the ranges cannot be determined.
uintptr_t module_mapped_extent(const std::string_view &module_name)
{
	GumModule *module = find_module_for_range_enumeration(module_name);
	if (!module)
		return 0;

	ExtentAccumulator acc;
	gum_module_enumerate_ranges(module, GUM_PAGE_READ,
				    accumulate_range, &acc);
	g_object_unref(module);
	if (acc.end <= acc.begin)
		return 0;
	return acc.end - acc.begin;
}
int from_cb_idx_to_attach_type(int idx)
{
	switch (idx) {
	case ATTACH_UPROBE_INDEX:
		return ATTACH_UPROBE;
	case ATTACH_UPROBE_OVERRIDE_INDEX:
		return ATTACH_UPROBE_OVERRIDE;
	case ATTACH_URETPROBE_INDEX:
		return ATTACH_URETPROBE;
	default:
		SPDLOG_ERROR("Unreachable branch reached!");
		return -1;
	}
}
} // namespace attach
} // namespace bpftime

extern "C" uint64_t bpftime_get_func_ret(uint64_t ctx, uint64_t *value,
					 uint64_t, uint64_t,
					 uint64_t) noexcept
{
	GumInvocationContext *gum_ctx =
		gum_interceptor_get_current_invocation();
	if (gum_ctx == NULL) {
		return -EOPNOTSUPP;
	}
	// ignore ctx;
	*value = (uint64_t)gum_invocation_context_get_return_value(gum_ctx);
	return 0;
}

extern "C" uint64_t bpftime_get_func_arg(uint64_t ctx, uint32_t n,
					 uint64_t *value, uint64_t,
					 uint64_t) noexcept
{
	GumInvocationContext *gum_ctx =
		gum_interceptor_get_current_invocation();
	if (gum_ctx == NULL) {
		return -EINVAL;
	}
	// ignore ctx;
	*value = (uint64_t)gum_cpu_context_get_nth_argument(
		gum_ctx->cpu_context, n);
	return 0;
}

extern "C" uint64_t bpftime_get_retval(uint64_t, uint64_t, uint64_t, uint64_t,
				       uint64_t) noexcept
{
	GumInvocationContext *gum_ctx =
		gum_interceptor_get_current_invocation();
	if (gum_ctx == NULL) {
		return -EOPNOTSUPP;
	}
	return (uintptr_t)gum_invocation_context_get_return_value(gum_ctx);
}
