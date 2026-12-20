// SPDX-License-Identifier: MIT
#include "bpftime_shm.hpp"
#include <cerrno>

namespace bpftime
{
using boost::interprocess::managed_shared_memory;

// Weak fallbacks. A process linking the kernel-user map library overrides each
// with a strong definition; a libbpf-free or macOS build keeps the fallback,
// which rejects the family instead of naming a libbpf symbol.
__attribute__((weak)) void *
bpftime_kernel_user_map_alloc(int, const char *, bpf_map_attr,
			      managed_shared_memory &, int *err_out) noexcept
{
	if (err_out)
		*err_out = -EOPNOTSUPP;
	return nullptr;
}
__attribute__((weak)) void
bpftime_kernel_user_map_free(int, void *, managed_shared_memory &) noexcept
{
}
__attribute__((weak)) void *
bpftime_kernel_user_map_lookup(int, void *, const void *) noexcept
{
	return nullptr;
}
__attribute__((weak)) long
bpftime_kernel_user_map_update(int, void *, const void *, const void *,
			       uint64_t) noexcept
{
	return -EOPNOTSUPP;
}
__attribute__((weak)) long
bpftime_kernel_user_map_delete(int, void *, const void *) noexcept
{
	return -EOPNOTSUPP;
}
__attribute__((weak)) int
bpftime_kernel_user_map_next_key(int, void *, const void *, void *) noexcept
{
	return -EOPNOTSUPP;
}
__attribute__((weak)) long
bpftime_kernel_user_perf_output(void *, const void *, unsigned long) noexcept
{
	return -EOPNOTSUPP;
}

__attribute__((weak)) bool
bpftime_resolve_kernel_task_layout(unsigned long *, long *, long *,
				   long *) noexcept
{
	return false;
}

__attribute__((weak)) long
bpftime_kernel_prog_test_run(int, const void *, unsigned long,
			     unsigned long *) noexcept
{
	return -ENOTSUP;
}
} // namespace bpftime
