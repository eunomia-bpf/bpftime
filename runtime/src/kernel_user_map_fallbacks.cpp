// SPDX-License-Identifier: MIT
#include "bpftime_shm.hpp"
#include "bpftime_gpu_hooks.hpp"
#include <cerrno>

namespace bpftime
{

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

// Weak fallbacks for a CPU-only build without the NVIDIA GPU attach backend;
// the backend's strong definitions override these when it is linked.
extern "C" __attribute__((weak)) int
bpftime_gpu_map_alloc(int, const char *, const bpftime::bpf_map_attr *)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) void bpftime_gpu_map_free(int)
{
}
extern "C" __attribute__((weak)) void *bpftime_gpu_map_lookup(int, const void *,
							      bool)
{
	return nullptr;
}
extern "C" __attribute__((weak)) long
bpftime_gpu_map_update(int, const void *, const void *, uint64_t, bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) long bpftime_gpu_map_delete(int, const void *,
							     bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) int bpftime_gpu_map_next_key(int, const void *,
							      void *, bool)
{
	return -EOPNOTSUPP;
}
extern "C" __attribute__((weak)) uint64_t bpftime_gpu_map_thread_count(int)
{
	return 0;
}

extern "C" __attribute__((weak)) void *bpftime_gpu_create_attach_state(void)
{
	return nullptr;
}
extern "C" __attribute__((weak)) void bpftime_gpu_destroy_attach_state(void *)
{
}
extern "C" __attribute__((weak)) void bpftime_gpu_start_watcher(void *)
{
}
extern "C" __attribute__((weak)) void bpftime_gpu_stop_watcher(void *)
{
}
extern "C" __attribute__((weak)) void *bpftime_gpu_comm_shared_mem(void *)
{
	return nullptr;
}
extern "C" __attribute__((weak)) bool bpftime_gpu_register_host_memory(void *,
								       size_t)
{
	return false;
}
extern "C" __attribute__((weak)) void bpftime_gpu_unregister_host_memory(void *)
{
}
extern "C" __attribute__((weak)) void bpftime_gpu_before_shm_unmap(void)
{
}

// Mach-O needs a definition when the local epoll companion is absent.
#ifdef __APPLE__
__attribute__((weak)) int bpftime_is_epoll_handler(int)
{
	return 0;
}
#endif
