/* SPDX-License-Identifier: MIT
 *
 * Exercises the rootless seccomp USER_NOTIF cBPF argument fast-path.
 *
 * Every syscall under test is issued through a raw x86_64 SYSCALL
 * instruction instead of libc: an LD_PRELOAD interposer would otherwise
 * answer libc calls inside the process before they ever reach the seccomp
 * filter, whereas Go-style raw syscalls (the production rootless workload)
 * traverse seccomp and are either allowed in-kernel or delivered to the
 * bpftime user-notification workers. The process runs with
 * BPFTIME_GO_SECCOMP=1 and bpftime-syscall-server preloaded.
 *
 * Each check prints one "check=<name>=<0|1> errno=<n>" line; the Rust
 * driver parses them. Exit status is non-zero when any check fails.
 */
#define _GNU_SOURCE
#include <stdio.h>
#if defined(__linux__) && defined(__x86_64__)
#include <errno.h>
#include <fcntl.h>
#include "raw_syscall.h"
#include <linux/bpf.h>
#include <linux/perf_event.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

static long raw_syscall(long nr, long a1, long a2, long a3, long a4, long a5,
			long a6)
{
	long ret = kernel_call(nr, a1, a2, a3, a4, a5, a6);
	if ((unsigned long)ret > -4096UL) {
		errno = (int)-ret;
		return -1;
	}
	return ret;
}

static int bpf_call(int cmd, union bpf_attr *attr)
{
	return raw_syscall(__NR_bpf, cmd, (long)attr, sizeof(*attr), 0, 0, 0);
}

#include "map_test.h"

static int failures;

// Evaluate the syscall before reading errno, regardless of argument order.
#define CHECK(name, expr) do { \
	int passed = (expr); \
	report(#name, passed, errno); \
} while (0)
#define FAILS(name, call, err) CHECK(name, (call) == -1 && errno == (err))
#define raw_close(fd) raw_syscall(__NR_close, fd, 0, 0, 0, 0, 0)
#define raw_unmap(p, n) raw_syscall(__NR_munmap, (long)(p), n, 0, 0, 0, 0)

static void report(const char *name, int ok, int err)
{
	if (!ok)
		failures++;
	printf("check=%s=%d errno=%d\n", name, ok ? 0 : 1, err);
}

static int raw_fcntl(int fd, int cmd, long arg)
{
	return raw_syscall(__NR_fcntl, fd, cmd, arg, 0, 0, 0);
}

static int raw_memlock(pid_t pid, const struct rlimit *limit, struct rlimit *old)
{
	return raw_syscall(__NR_prlimit64, pid, RLIMIT_MEMLOCK,
			   (long)limit, (long)old, 0, 0);
}

static int same_limit(struct rlimit a, struct rlimit b)
{
	return a.rlim_cur == b.rlim_cur && a.rlim_max == b.rlim_max;
}

static void *anonymous_page(void)
{
	return (void *)raw_syscall(__NR_mmap, 0, 4096, PROT_READ | PROT_WRITE,
				   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
}

int main(int argc, char **argv)
{
	/* Keep completed checks visible if the parent observes a fatal signal. */
	setvbuf(stdout, NULL, _IOLBF, 0);
	if (argc == 2 && strcmp(argv[1], "--tracefs-write") == 0) {
		const char *paths[] = { "/sys/kernel/tracing/kprobe_events",
			"/sys/kernel/tracing/uprobe_events" };
		const int flags[] = { O_WRONLY | O_CLOEXEC, O_RDWR | O_CLOEXEC };
		int ok = 1;
		for (unsigned i = 0; i < 2; ++i) {
			int read_fd = (int)syscall(__NR_openat, (long)AT_FDCWD,
				(long)paths[i], (long)(O_RDONLY | O_CLOEXEC), 0L);
			if (read_fd < 0) { ok = 0; continue; }
			close(read_fd);
			for (unsigned j = 0; j < 2; ++j) {
				int native = (int)raw_syscall(__NR_openat,
					AT_FDCWD, (long)paths[i], flags[j], 0, 0, 0);
				int native_error = errno;
				int redirected = (int)syscall(__NR_openat,
					(long)AT_FDCWD, (long)paths[i], (long)flags[j], 0L);
				int redirected_error = errno;
				ok &= (native >= 0) == (redirected >= 0);
				if (native < 0) ok &= native_error == redirected_error;
				else raw_close(native);
				if (redirected >= 0) close(redirected);
			}
		}
		CHECK(tracefs_syscall_native_write, ok);
		printf("SUMMARY failures=%d\n", failures);
		return failures == 0 ? 0 : 1;
	}
	/* Query the active mode directly, including inherited filters. */
	long mode = raw_syscall(__NR_prctl, PR_GET_SECCOMP, 0, 0, 0, 0, 0);
	report("seccomp_mode", mode == 2, mode < 0 ? errno : (int)mode);

	const struct rlimit unlimited = { RLIM_INFINITY, RLIM_INFINITY };
	/* The same raw prlimit64 used by Go's MEMLOCK setup must succeed
	 * without granting the process additional real locked memory. */
	{
		struct rlimit bound = { 65536, 65536 }, old = { 0, 0 };
		struct rlimit invalid = { 2, 1 };
		CHECK(memlock_bound, !raw_memlock(0, &bound, NULL));
		errno = E2BIG;
		CHECK(memlock_raise, !raw_memlock(0, &unlimited, &old) &&
		      errno == E2BIG && same_limit(old, bound));
		CHECK(memlock_self_pid, !raw_memlock(getpid(), &unlimited, NULL));
		old = unlimited;
		CHECK(memlock_alias, !raw_memlock(0, &old, &old) && same_limit(old, bound));
		CHECK(memlock_setrlimit, !raw_syscall(__NR_setrlimit, RLIMIT_MEMLOCK,
						      (long)&unlimited, 0, 0, 0, 0));
		CHECK(memlock_physical_limit, !raw_memlock(0, NULL, &old) && same_limit(old, bound));
		struct rlimit *bad = (struct rlimit *)1;
		FAILS(memlock_invalid_range, raw_memlock(0, &invalid, NULL), EINVAL);
		FAILS(memlock_bad_new, raw_memlock(0, bad, NULL), EFAULT);
		FAILS(memlock_bad_old, raw_memlock(0, &unlimited, bad), EFAULT);
		FAILS(nofile_raise_denied, raw_syscall(__NR_prlimit64, 0, RLIMIT_NOFILE,
						       (long)&unlimited, 0, 0, 0), EPERM);
	}

	/* Anonymous mmap/munmap: allowed directly in-kernel. */
	{
		void *p = anonymous_page();
		int ok = p != MAP_FAILED;
		if (ok) {
			memset(p, 0xA5, 4096);
			ok = ((unsigned char *)p)[1023] == 0xA5;
			ok &= !raw_unmap(p, 4096);
		}
		CHECK(anon_mmap_munmap, ok);
	}

	/* mremap is no longer trapped (no emulated handler): kernel handles
	 * it and the relocated contents must survive. */
	{
		void *p = anonymous_page();
		int ok = p != MAP_FAILED;
		if (ok) {
			((unsigned char *)p)[0] = 0x5A;
			void *q = (void *)raw_syscall(
				__NR_mremap, (long)p, 4096, 8192,
				MREMAP_MAYMOVE, 0, 0);
			ok = q != MAP_FAILED && ((unsigned char *)q)[0] == 0x5A;
			if (q == MAP_FAILED)
				raw_unmap(p, 4096);
			else
				raw_unmap(q, 8192);
		}
		CHECK(mremap, ok);
	}

	/* brk left the filter: a raw brk(0)/brk(same) round trip runs in the
	 * kernel, and ordinary malloc/free must keep working. */
	{
		long current = raw_syscall(__NR_brk, 0, 0, 0, 0, 0, 0);
		long again = raw_syscall(__NR_brk, current, 0, 0, 0, 0, 0);
		CHECK(brk_raw, current > 0 && again == current);
	}
	/* libc malloc/free (brk-based on small arenas, mmap for large ones)
	 * must keep working with the filter installed. */
	{
		void *p = malloc(1UL << 20);
		int ok = p != NULL;
		if (ok) {
			memset(p, 0x3C, 1UL << 20);
			ok = ((unsigned char *)p)[(1UL << 20) - 1] == 0x3C;
		}
		free(p);
		CHECK(brk_malloc, ok);
	}

	int pipefds[2];
	if (pipe(pipefds) != 0) {
		CHECK(pipe_setup, 0);
		return 1;
	}

	/* F_GETFL/F_SETFL: non-DUPFD fcntls run in-kernel. */
	{
		long fl = raw_fcntl(pipefds[0], F_GETFL, 0);
		int ok = fl >= 0;
		if (ok) {
			long r = raw_fcntl(pipefds[0], F_SETFL, fl | O_NONBLOCK);
			ok = r == 0;
			fl = raw_fcntl(pipefds[0], F_GETFL, 0);
			ok = ok && fl >= 0 && (fl & O_NONBLOCK);
			raw_fcntl(pipefds[0], F_SETFL, fl & ~O_NONBLOCK);
		}
		CHECK(fcntl_getfl_setfl, ok);
	}

	/* FIONREAD on a pipe is a non-perf ioctl type: in-kernel. */
	{
		const char msg[7] = "abcdefg";
		ssize_t written = write(pipefds[1], msg, sizeof(msg));
		int ready = -1;
		long r = raw_syscall(__NR_ioctl, pipefds[0], FIONREAD, (long)&ready, 0, 0, 0);
		CHECK(ioctl_fionread, written == sizeof(msg) && !r && ready == sizeof(msg));
	}

	/* A BPF map comes from the emulated bpf() trap; its fd is a fake
	 * kernel fd. Successful creation proves the filter is installed and
	 * delivering notifications. */
	int map_fd = map_create(BPF_MAP_TYPE_HASH, 4, 8, 8, 0);
	report("bpf_map_create", map_fd >= 0, map_fd < 0 ? errno : 0);
	if (map_fd >= 0) {
		/* F_DUPFD_CLOEXEC must still trap: handle_fcntl registers the
		 * new fd as a bpftime map fd, so map operations on it work. */
		int dup_fd = raw_fcntl(map_fd, F_DUPFD_CLOEXEC, 3);
		int cloexec = dup_fd >= 0 && (fcntl(dup_fd, F_GETFD) & FD_CLOEXEC);
		uint32_t key = 7;
		uint64_t value = 0x1122334455667788ULL, seen = 0;
		int updated = map_update(dup_fd, &key, &value, BPF_ANY);
		int looked_up = map_lookup(dup_fd, &key, &seen);
		CHECK(fcntl_dupfd_cloexec_map, cloexec && !updated && !looked_up && seen == value);
		if (dup_fd >= 0)
			close(dup_fd);

		/* A forked child inherits the seccomp USER_NOTIF filter (as Go
		 * forkAndExecInChild does before execve). Closing map_fd in
		 * the child must run in-kernel for the child only and must NOT
		 * destroy the parent's emulated map_fd. */
		int gate[2], status = 0, fork_ok = 0;
		if (pipe(gate))
			_exit(3);
		pid_t child = fork();
		if (child == 0) {
			char byte;
			raw_close(gate[1]);
			if (raw_syscall(__NR_read, gate[0], (long)&byte, 1, 0, 0, 0) != 1)
				_exit(4);
			long rc = raw_close(map_fd);
			/* Pre-5.5 kernels lack FLAG_CONTINUE. Both ENOSYS and
			 * EBADF are translated to -1 and errno by raw_syscall. */
			if (rc)
				_exit(rc == -1 && errno == ENOSYS ? 0 : 1);
			_exit(raw_fcntl(map_fd, F_GETFD, 0) == -1 && errno == EBADF ? 0 : 2);
		}
		if (child > 0) {
			FAILS(memlock_foreign_pid, raw_memlock(child, &unlimited, NULL), EPERM);
			raw_syscall(__NR_write, gate[1], (long)"x", 1, 0, 0, 0);
			pid_t waited;
			do {
				waited = waitpid(child, &status, 0);
			} while (waited < 0 && errno == EINTR);
			uint64_t after_fork = 0;
			fork_ok = waited == child && WIFEXITED(status) && !WEXITSTATUS(status) &&
				  !map_lookup(map_fd, &key, &after_fork) && after_fork == value;
		}
		raw_close(gate[0]);
		raw_close(gate[1]);
		CHECK(fork_child_close_passthrough, fork_ok);

		/* Ringbuf map fd mmap must trap and return the emulated
		 * consumer page; a kernel mmap on the /dev/null-backed fake
		 * fd would fail with ENODEV. */
		const uint32_t ring_size = 256U * 1024U;
		int rb_fd = map_create(BPF_MAP_TYPE_RINGBUF, 0, 0, ring_size, 0);
		int mmap_ok = 0;
		if (rb_fd >= 0) {
			void *page = (void *)raw_syscall(
				__NR_mmap, 0, ring_size,
				PROT_READ | PROT_WRITE, MAP_SHARED, rb_fd, 0);
			mmap_ok = page != MAP_FAILED;
			if (mmap_ok)
				raw_unmap(page, ring_size);
			close(rb_fd);
		}
		CHECK(mmap_ringbuf_map, mmap_ok);
		close(map_fd);
	}

	/* Software perf event fd: PERF_EVENT_IOC_ENABLE has type '$' (0x24)
	 * and must trap; the emulated enable returns 0 where a kernel ioctl
	 * on the fake fd would return ENOTTY. */
	{
		struct perf_event_attr attr = {
			.type = PERF_TYPE_SOFTWARE, .size = sizeof(attr),
			.config = PERF_COUNT_SW_CPU_CLOCK,
		};
		int perf_fd = raw_syscall(__NR_perf_event_open, (long)&attr, -1, 0, -1, 0, 0);
		int ok = perf_fd >= 0;
		if (ok) {
			ok = !raw_syscall(__NR_ioctl, perf_fd, PERF_EVENT_IOC_ENABLE, 0, 0, 0, 0);
			ok &= !raw_syscall(__NR_ioctl, perf_fd, PERF_EVENT_IOC_DISABLE, 0, 0, 0, 0);
			close(perf_fd);
		}
		CHECK(ioctl_perf_event_enable, ok);
	}

	close(pipefds[0]);
	close(pipefds[1]);
	printf("SUMMARY failures=%d\n", failures);
	fflush(stdout);
	/* Leave via _exit instead of returning from main: the preload's
	 * detached seccomp worker threads are never joined, and a full glibc
	 * exit runs global/atexit teardown that races those workers and
	 * crashes the process after every check has already passed. The
	 * runtimes this fast-path targets (e.g. Go) terminate with a raw
	 * exit_group and never run that teardown either. */
	_exit(failures == 0 ? 0 : 1);
}
#else
int main(void)
{
	printf("SUMMARY skipped=1\n");
	return 0;
}
#endif
