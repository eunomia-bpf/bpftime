// SPDX-License-Identifier: MIT
#pragma once
#include <linux/bpf.h>
#include <linux/perf_event.h>
#include <sys/syscall.h>
#include <sys/epoll.h>
#include <cstdio>
#include <cstdint>
#include <dlfcn.h>

extern "C" {
long bpftime_posix(long, long = 0, long = 0, long = 0, long = 0, long = 0,
		   long = 0);
int bpftime_open(const char *, int, unsigned);
FILE *bpftime_fopen(const char *, const char *);
void bpftime_context_hooks(bool);
int bpftime_syscall_server_prewarm();
}
constexpr int MOCKED_UPROBE_TYPE_VALUE = 9;

// Drive the same dispatch as preload, without interposing on the test runner.
struct syscall_context {
	syscall_context()
	{
		install_handle_fd_hooks();
	}
	~syscall_context()
	{
		bpftime_context_hooks(false);
	}
	void install_handle_fd_hooks()
	{
		bpftime_context_hooks(true);
	}
	bool try_startup()
	{
		return bpftime_syscall_server_prewarm() == 0;
	}
	long handle_sysbpf(int cmd, union bpf_attr *a, size_t n)
	{
		return bpftime_posix(SYS_bpf, cmd, (long)a, n);
	}
	int handle_perfevent(perf_event_attr *a, int pid, int cpu, int group,
			     unsigned long flags)
	{
		return bpftime_posix(SYS_perf_event_open, (long)a, pid, cpu,
				     group, flags);
	}
	int handle_close(int fd)
	{
		return bpftime_posix(SYS_close, fd);
	}
	int handle_openat(int d, const char *p, int f, unsigned mode)
	{
		return bpftime_posix(SYS_openat, d, (long)p, f, mode);
	}
	int handle_open(const char *p, int f, unsigned mode)
	{
		return bpftime_open(p, f, mode);
	}
	FILE *handle_fopen(const char *p, const char *m)
	{
		return bpftime_fopen(p, m);
	}
	int handle_memfd_create(const char *p, int f)
	{
		return bpftime_posix(SYS_memfd_create, (long)p, f);
	}
	int handle_ioctl(int fd, unsigned long req, unsigned long arg)
	{
		return bpftime_posix(SYS_ioctl, fd, req, arg);
	}
	int handle_dup3(int fd, int to, int flags)
	{
		return bpftime_posix(SYS_dup3, fd, to, flags);
	}
	int handle_epoll_create1(int flags)
	{
		return bpftime_posix(SYS_epoll_create1, flags);
	}
	int handle_epoll_ctl(int ep, int op, int fd, epoll_event *e)
	{
		return bpftime_posix(SYS_epoll_ctl, ep, op, fd, (long)e);
	}
	int handle_epoll_wait(int ep, epoll_event *e, int n, int t)
	{
		return bpftime_posix(SYS_epoll_pwait, ep, (long)e, n, t);
	}
	void *handle_mmap64(void *p, size_t n, int prot, int f, int fd,
			    long off)
	{
		return (void *)bpftime_posix(SYS_mmap, (long)p, n, prot, f, fd,
					     off);
	}
	int handle_munmap(void *p, size_t n)
	{
		return bpftime_posix(SYS_munmap, (long)p, n);
	}
};
