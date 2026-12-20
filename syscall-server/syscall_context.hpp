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
public:
	// Reserve a kernel fd backing a mocked BPF handle. The result is
	// always >= min_fd (default 3) and fits the handler pool; failures
	// return -1.
	int reserve_handle_fd(int min_fd = 3);
	// Close a descriptor reserved through the handle fd hooks.
	void release_handle_fd(int fd)
	{
		orig_close_fn(fd);
	}
	// Install the runtime handle fd hooks so every handle created in
	// this process reserves a real kernel descriptor for its lifetime.
	void install_handle_fd_hooks();

    private:
	// Own the reservation (or a newly opened kernel fd) until create
	// succeeds, including when it unwinds through this frame.
	template <typename Fn> int with_reserved_fd(Fn &&create, int fd = -1)
	{
		if (fd < 0)
			fd = reserve_handle_fd();
		if (fd < 0)
			return -1;
		struct fd_guard {
			close_fn close;
			int fd;
			~fd_guard()
			{
				if (fd >= 0)
					close(fd);
			}
		};
		int id;
		{
			fd_guard guard{ orig_close_fn, fd };
			errno = 0;
			id = create(fd);
			if (id >= 0)
				guard.fd = -1;
		}
		return finish_syscall(id);
	}
	static long finish_syscall(long rc) noexcept;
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
	// True when the shared mock-active gate (including run_with_kernel)
	// forces a handler to pass the syscall through to the host unchanged.
	bool mocking_gate_blocks() const noexcept;
	// Forward an emulated bpf()/perf_event_open() request to the real
	// kernel syscall with the exact kernel-ABI argument packing.
	inline long forward_bpf_to_kernel(int cmd, union bpf_attr *attr,
					  size_t size) noexcept;
	inline int forward_perf_event_open(perf_event_attr *attr, pid_t pid,
					   int cpu, int group_fd,
					   unsigned long flags);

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
