#include "frida_attach_utils.hpp"
#include <cerrno>
#include <filesystem>
#include <frida-gum.h>
#include <optional>
#include <spdlog/spdlog.h>
#if __APPLE__
#include <mach-o/dyld.h>
#endif

namespace bpftime
{
namespace attach
{
#if __APPLE__
extern "C" void *bpftime_attach_rs_find_function_addr_by_name(const char *name) noexcept
{
	if (auto ptr = gum_find_function(name); ptr)
		return ptr;
	if (auto ptr = (void *)(uintptr_t)gum_module_find_global_export_by_name(
		    name);
	    ptr)
		return ptr;
	return nullptr;
}

extern "C" void *bpftime_attach_rs_get_module_base_addr(const char *module_name) noexcept
{
	// Frida 17's gum_process_find_module_by_name() has no empty-string
	// alias for the main program, so resolve it explicitly.
	char exec_storage[4096];
	if (!module_name || module_name[0] == '\0') {
		if (bpftime_attach_rs_executable_path(exec_storage, sizeof(exec_storage)) < 0) return nullptr;
		module_name = exec_storage;
	}
	GumModule *module = gum_module_load(module_name, nullptr);
	if (!module)
		module = gum_process_find_module_by_name(module_name);
	if (!module)
		return nullptr;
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

// gum's module lookup matches a full path for the base address but, for range
// enumeration, only the executable name (the basename) is matched; a full path
// yields zero ranges. Try the given name and then the basename so a path from
// an attach spec still resolves.
GumModule *find_module_for_range_enumuration(std::string_view module_name)
{
	char exe[4096];
	if (module_name.empty() && bpftime_attach_rs_executable_path(exe, sizeof(exe)) < 0) return nullptr;
	const std::string name = module_name.empty() ? exe : std::string(module_name);
	GumModule *module = gum_process_find_module_by_name(name.c_str());
	if (!module) {
		const auto slash = name.find_last_of('/');
		if (slash != std::string::npos && slash + 1 < name.size())
			module = gum_process_find_module_by_name(
				name.c_str() + slash + 1);
	}
	return module;
}
} // namespace

extern "C" int32_t bpftime_attach_rs_module_contains_address(const uint8_t *p, size_t n, uint64_t address) noexcept
{
	std::string_view module_name(reinterpret_cast<const char *>(p), n);
	AddressLookup lookup{ address };
	GumModule *module = find_module_for_range_enumuration(module_name);
	if (!module)
		return false;
	gum_module_enumerate_ranges(module, GUM_PAGE_READ, find_mapped_address,
				    &lookup);
	g_object_unref(module);
	return lookup.found;
}

extern "C" uint64_t bpftime_attach_rs_module_mapped_extent(const uint8_t *p, size_t n) noexcept
{
	std::string_view module_name(reinterpret_cast<const char *>(p), n);
	GumModule *module = find_module_for_range_enumuration(module_name);
	if (!module)
		return 0;
	ExtentAccumulator acc;
	gum_module_enumerate_ranges(module, GUM_PAGE_READ, accumulate_range,
				    &acc);
	g_object_unref(module);
	if (acc.end <= acc.begin)
		return 0;
	return acc.end - acc.begin;
}

extern "C" void *bpftime_attach_rs_resolve_function_addr_by_module_offset(const uint8_t *p, size_t n, uint64_t func_offset) noexcept
{
	std::string_view module_name(reinterpret_cast<const char *>(p), n);
	char exec_path[4096];
	if (bpftime_attach_rs_executable_path(exec_path, sizeof(exec_path)) < 0) return nullptr;
	std::error_code ec;
	const std::string resolved_name =
		(module_name.empty() ||
		 std::filesystem::equivalent(module_name, exec_path, ec)) ?
			"" :
			std::string(module_name);
	void *module_base_addr =
		bpftime_attach_rs_get_module_base_addr(resolved_name.c_str());
	if (!module_base_addr) {
		SPDLOG_INFO("Failed to find module base address for {}",
			    module_name);
		return nullptr;
	}
	const auto base = reinterpret_cast<uintptr_t>(module_base_addr);
	if (func_offset > UINTPTR_MAX - base ||
	    !bpftime_attach_rs_module_contains_address(reinterpret_cast<const uint8_t *>(resolved_name.data()), resolved_name.size(), base + func_offset)) {
		SPDLOG_ERROR("Module offset 0x{:x} is not mapped in {}",
			     func_offset, module_name);
		return nullptr;
	}
	return reinterpret_cast<void *>(base + func_offset);
}

extern "C" int32_t bpftime_attach_rs_is_module_mapped(const char *module_name) noexcept
{
	if (!module_name || module_name[0] == '\0')
		return true;
	const uint32_t img_cnt = _dyld_image_count();
	for (uint32_t i = 0; i < img_cnt; ++i) {
		const char *img = _dyld_get_image_name(i);
		if (!img)
			continue;
		std::error_code ec;
		if (module_name == img ||
		    (std::filesystem::exists(img, ec) &&
		     std::filesystem::equivalent(module_name, img, ec)))
			return true;
	}
	return false;
}
#endif // __APPLE__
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
