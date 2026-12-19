#ifndef _BPFTIME_FRIDA_ATTACH_UTILS_HPP
#define _BPFTIME_FRIDA_ATTACH_UTILS_HPP
#include "frida_flat_tables.hpp"
#include <cstdint>
#include <string_view>
namespace bpftime
{
namespace attach
{
// Return the function address in a certain module, providing the function
// offset in the module
void *
resolve_function_addr_by_module_offset(const std::string_view &module_name,
				       uintptr_t func_offset);
// Resolve /proc/<pid>/map_files/<start>-<end> to the underlying mapped path
// and write it NUL terminated into out. Other module names are copied
// unchanged. Returns 0 on success, -ENOENT when the map_files path has no
// live mapping, and -ENAMETOOLONG when the result does not fit.
int resolve_mapped_module_path(const std::string_view &module_name, char *out,
			       std::size_t out_size);
// Lookup a function address by its symbol name
void *find_function_addr_by_name(const char *name);
// Get the base address of a certain module
void *get_module_base_addr(const char *module_name);
// Size of the module's mapped extent, used to bound a spec-supplied offset.
// Returns 0 when the ranges cannot be determined.
uintptr_t module_mapped_extent(const std::string_view &module_name);
// Whether @address falls inside one of the module's readable mappings.
bool module_contains_address(std::string_view module_name, uintptr_t address);
// transform from callback variant index to attach type
int from_cb_idx_to_attach_type(int idx);

// Helper implementation of bpf_get_func_ret
extern "C" uint64_t bpftime_get_func_ret(uint64_t ctx, uint64_t *value,
					 uint64_t, uint64_t,
					 uint64_t) noexcept;
// Helper implementation of bpf_get_func_arg
extern "C" uint64_t bpftime_get_func_arg(uint64_t ctx, uint32_t n,
					 uint64_t *value, uint64_t,
					 uint64_t) noexcept;
// Helper implementation of bpf_get_retval
extern "C" uint64_t bpftime_get_retval(uint64_t, uint64_t, uint64_t, uint64_t,
				       uint64_t) noexcept;
} // namespace attach
} // namespace bpftime
#endif
