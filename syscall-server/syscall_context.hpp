/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _SYSCALL_CONTEXT_HPP
#define _SYSCALL_CONTEXT_HPP
#include "bpftime_config.hpp"
#include <array>
#if defined(__linux__)
#include "linux/perf_event.h"
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>
#include <sys/types.h>
#include <spdlog/spdlog.h>
#include <atomic>
#include <mutex>
#include <string>
#include <cstdint>
// #include "pos/include/common.h"
// #include "pos/include/utils/command_caller.h"
// #include "pos/cli/cli.h"

constexpr const int MOCKED_UPROBE_TYPE_VALUE = 9;
constexpr const int MOCKED_URETPROBE_BIT = 0;

constexpr const int MOCKED_KPROBE_TYPE_VALUE = 8;
constexpr const int MOCKED_KRETPROBE_BIT = 0;


class syscall_context {
	using syscall_fn = long (*)(long, ...);
	using close_fn = int (*)(int);
	using mmap64_fn = void *(*)(void *, size_t, int, int, int, off64_t);
	using mmap_fn = void *(*)(void *, size_t, int, int, int, off_t);
	using ioctl_fn = int (*)(int fd, unsigned long req, unsigned long);
	using epoll_craete1_fn = int (*)(int);
	using epoll_ctl_fn = int (*)(int, int, int, struct epoll_event *);
	using epoll_wait_fn = int (*)(int, struct epoll_event *, int, int);
	using munmap_fn = int (*)(void *, size_t);
	using openat_fn = int (*)(int, const char *, int, ...);
	using open_fn = int (*)(const char *, int, ...);
	using fopen_fn = FILE *(*)(const char *, const char *);

	close_fn orig_close_fn = nullptr;
	mmap64_fn orig_mmap64_fn = nullptr;
	ioctl_fn orig_ioctl_fn = nullptr;
	epoll_craete1_fn orig_epoll_create1_fn = nullptr;
	epoll_ctl_fn orig_epoll_ctl_fn = nullptr;
	epoll_wait_fn orig_epoll_wait_fn = nullptr;
	munmap_fn orig_munmap_fn = nullptr;
	openat_fn orig_openat_fn = nullptr;
	open_fn orig_open_fn = nullptr;
	mmap_fn orig_mmap_fn = nullptr;
	fopen_fn orig_fopen_fn = nullptr;

	std::mutex map_in_map_mutex;
	// Map fds the caller closed while a loaded program still references
	// them. Their slot and fd number stay reserved until the last such
	// program is closed, matching the kernel's program-held map reference.
	std::array<std::atomic<uint64_t>, MAX_MAX_FD_COUNT / 64>
		deferred_map_closes{};
	// Per-fd bitmap of progs loaded for the bpf_iter_task BTF target; only
	// their links take the BPF_ITER_CREATE emulation. Process-local state.
	std::array<std::atomic<uint64_t>, MAX_MAX_FD_COUNT / 64>
		iter_task_progs{};
	// SEC("iter/task") link target resolved at BPF_LINK_CREATE; pid/tid
	// zero/zero selects the default whole-task sweep.
	struct iter_task_link_target {
		uint32_t pid = 0;
		uint32_t tid = 0;
	};
	// Process-local, lock-free flat .bss storage of those targets, indexed
	// directly by link fd: an occupancy bitmap publishes a slot and each
	// target is one naturally-aligned 64-bit atomic packing pid/tid. Links
	// on distinct fds never contend and a racing close only clears the
	// slot, so no mutex and no heap container are needed while the
	// kernel-shaped bpf_link_create_args union in shared memory stays
	// byte-for-byte unchanged. Link fds are bounded by the configured
	// handler capacity (DEFAULT_MAX_FD_COUNT, enforced in
	// handler_manager::set_handler); a link fd at or beyond the capacity is
	// not recorded and BPF_ITER_CREATE keeps the kernel fallback.
	std::array<std::atomic<uint64_t>, DEFAULT_MAX_FD_COUNT / 64>
		iter_task_link_fds{};
	std::array<std::atomic<uint64_t>, DEFAULT_MAX_FD_COUNT>
		iter_task_link_targets{};
	bool original_functions_resolved_ = false;
	bool init_original_functions() noexcept
	{
		bool ok = true;
		auto require_symbol = [&ok](const char *name) -> void * {
			void *symbol = dlsym(RTLD_NEXT, name);
			if (symbol == nullptr) {
				SPDLOG_ERROR("Unable to resolve original {}",
					     name);
				ok = false;
			}
			return symbol;
		};

		orig_epoll_wait_fn =
			(epoll_wait_fn)require_symbol("epoll_wait");
		orig_epoll_ctl_fn = (epoll_ctl_fn)require_symbol("epoll_ctl");
		orig_epoll_create1_fn =
			(epoll_craete1_fn)require_symbol("epoll_create1");
		orig_ioctl_fn = (ioctl_fn)require_symbol("ioctl");
		orig_syscall_fn = (syscall_fn)require_symbol("syscall");
		orig_close_fn = (close_fn)require_symbol("close");
		orig_munmap_fn = (munmap_fn)require_symbol("munmap");
		orig_mmap_fn = (mmap_fn)require_symbol("mmap");
		orig_mmap64_fn = (mmap64_fn)orig_mmap_fn;
		orig_openat_fn = (openat_fn)require_symbol("openat");
		orig_open_fn = (open_fn)require_symbol("open");
		orig_fopen_fn = (fopen_fn)dlsym(RTLD_NEXT, "fopen");
		if (orig_fopen_fn == nullptr)
			orig_fopen_fn = (fopen_fn)dlsym(RTLD_NEXT, "fopen64");
		if (orig_fopen_fn == nullptr) {
			SPDLOG_ERROR("Unable to resolve original fopen");
			ok = false;
		}
		if (!ok)
			return false;

		// To avoid polluting other child processes,
		// unset the LD_PRELOAD env var after syscall context being
		// initialized
		unsetenv("LD_PRELOAD");
		return true;
	}

	int create_kernel_bpf_map(int fd, int bpftime_map_type);
	int create_kernel_bpf_prog_in_userspace(int cmd, union bpf_attr *attr,
						size_t size);
	// Reserve a plain kernel fd for a mocked BPF handle. On Linux the
	// fd is a dup of an open /dev/null descriptor: no filesystem path
	// is created or unlinked, the result is always >= 3 (standard
	// descriptors are never handed out), and the close-on-exec flag
	// follows close_on_exec. Non-Linux builds fall back to
	// create_unlinked_mock_fd(), whose guarantees match the previous
	// behavior.
	int reserve_handle_fd(bool close_on_exec);
	// try loading the bpf syscall helpers.
	// if the syscall original function is not prepared, it will cause a
	// segfault.
	// try_startup() is public: see the declaration near the ctor.
	bool mock_enabled_for_current_thread() const noexcept;
	// Single gate every mocked handler checks before emulating a syscall:
	// mocking is active only when enabled for this thread, CUDA is not being
	// initialized, and post-initialization mocking is still on. Handlers
	// must call this instead of re-reading the three conditions separately.
	bool mock_active_for_current_thread() const noexcept;

	// enable userspace eBPF runing with kernel eBPF.
	bool run_with_kernel = false;
	// allow programs to by pass the verifier
	// some extensions are not supported by the verifier, so we need to
	// by pass the verifier to make it work.
	std::string by_pass_kernel_verifier_pattern;

	void load_config_from_env();
	long handle_map_update(int fd, const void *key, const void *value,
			       uint64_t flags);
	long handle_map_delete(int fd, const void *key);
	void release_map_in_map_refs(int outer_fd);
	void release_owned_map_fd(int fd);

    public:
	// enable mock the syscall behavior in userspace
	std::atomic<bool> enable_mock{ true };
	// Initializing CUDA
	std::atomic<bool> initializing_cuda{ false };
	// Whether enable mock after syscall server has been initialized
	std::atomic<bool> enable_mock_after_initialized{ true };
	syscall_context();
	virtual ~syscall_context();
	// False when required libc symbols could not be resolved.
	bool original_functions_resolved() const noexcept { return original_functions_resolved_; }
	syscall_fn orig_syscall_fn = nullptr;
	// Public, recursion-safe one-time startup. It holds mock_disable_depth for
	// its whole duration so the SHM/mmap syscalls issued during initialization
	// hit the real libc instead of re-entering interposed handlers (which would
	// deadlock on the same std::call_once). Use this, never start_up()
	// directly, when pre-warming before installing the seccomp filter.
	bool try_startup();

#if __linux__
	long handle_prlimit64(pid_t pid, unsigned int resource,
			      const void *new_limit, void *old_limit) noexcept;
#endif

	// handle syscall
	int handle_close(int);
	long handle_sysbpf(int cmd, union bpf_attr *attr, size_t size);
	int handle_perfevent(perf_event_attr *attr, pid_t pid, int cpu,
			     int group_fd, unsigned long flags);
	void *handle_mmap64(void *addr, size_t length, int prot, int flags,
			    int fd, off64_t offset);
	void *handle_mmap(void *addr, size_t length, int prot, int flags,
			  int fd, off_t offset);

	int handle_ioctl(int fd, unsigned long req, unsigned long data);
	int handle_epoll_create1(int);
	int handle_epoll_ctl(int epfd, int op, int fd, epoll_event *evt);
	int handle_epoll_wait(int epfd, epoll_event *evt, int maxevents,
			      int timeout);
	int handle_munmap(void *addr, size_t size);
	int handle_openat(int fd, const char *file, int oflag,
			  unsigned short mode);
	int handle_open(const char *file, int oflag, unsigned short mode);
	FILE *handle_fopen(const char *pathname, const char *flags);
	int handle_dup3(int oldfd, int newfd, int flags);
	long handle_fcntl(int fd, int cmd, unsigned long arg);
	int handle_memfd_create(const char *name, int flags);

	// Run the real libc open/fopen and, when an unprivileged map_files
	// open is denied with EPERM/EACCES, retry the validated backing-file
	// resolution without requiring CAP_SYS_ADMIN or CAP_SYS_PTRACE.
	int openat_with_map_files_fallback(int fd, const char *file, int oflag,
					   unsigned short mode);
	int open_with_map_files_fallback(const char *file, int oflag,
					 unsigned short mode);
	FILE *fopen_with_map_files_fallback(const char *pathname,
					    const char *flags);

	// Set once a loader creates a SW_CPU_CLOCK / SW_TASK_CLOCK software
	// perf event so loaders without clock-based sampling never enter the
	// sampler poll path or instantiate a second attach context.
	std::atomic<bool> has_software_perf_clock_events_{ false };

#if defined(BPFTIME_ENABLE_CUDA_ATTACH)
	bool initialize_cuda();
	int poll_gpu_ringbuf_map(int mapfd, void *ctx,

				 void (*)(const void *, uint64_t, void *));
#endif
};

#endif
