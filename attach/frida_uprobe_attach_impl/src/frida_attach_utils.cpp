#include "frida_attach_utils.hpp"
#include "frida_uprobe_attach_impl.hpp"
#include "proc_maps_utils.hpp"
#include <filesystem>
#include <optional>
#include <spdlog/spdlog.h>
#include <frida-gum.h>
namespace bpftime
{
namespace attach
{
std::optional<std::string>
resolve_mapped_module_path(const std::string_view &module_name)
{
	return proc_maps::resolve_mapped_module_path(module_name);
}

void *
resolve_function_addr_by_module_offset(const std::string_view &module_name,
				       uintptr_t func_offset)
{
	auto exec_path = proc_maps::get_executable_path();
	std::error_code ec;
	// Resolve the executable alias the same way for the base and its VMAs.
	const std::string resolved_name =
		(module_name.empty() ||
		 std::filesystem::equivalent(module_name, exec_path, ec))
			? "" : std::string(module_name);
#if __linux__
	const std::string &target_path =
		resolved_name.empty() ? exec_path : resolved_name;
	if (void *vma_addr = proc_maps::resolve_exec_vma_by_file_offset(
		    target_path, func_offset)) {
		return vma_addr;
	}
#endif
	void *module_base_addr = get_module_base_addr(resolved_name.c_str());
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
	    !module_contains_address(resolved_name, base + func_offset)) {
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
	// Frida 17's gum_process_find_module_by_name() has no empty-string
	// alias for the main program on either Linux or Darwin, so resolve it
	// explicitly.
	std::string exec_storage;
	if (!module_name || module_name[0] == '\0') {
		exec_storage = proc_maps::get_executable_path();
		module_name = exec_storage.c_str();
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

namespace {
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
	// Frida 17's gum_process_find_module_by_name() has no empty-string
	// alias for the main program on either Linux or Darwin, so resolve it
	// explicitly.
	const std::string name = module_name.empty()
					 ? proc_maps::get_executable_path()
					 : std::string(module_name);
	GumModule *module = gum_process_find_module_by_name(name.c_str());
	if (!module) {
		const auto slash = name.find_last_of('/');
		if (slash != std::string::npos && slash + 1 < name.size()) {
			module = gum_process_find_module_by_name(
				name.c_str() + slash + 1);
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
