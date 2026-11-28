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
 * Each check prints one "check=<name>=<0|1> errno=<n>" line; the Catch2
 * driver parses them. Exit status is non-zero when any check fails.
 */
#define _GNU_SOURCE
#include <signal.h>
#include <sys/ucontext.h>
#if defined(__linux__) && defined(__x86_64__)
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <pthread.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <time.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

/* A death by signal loses the stack, so the killing frame has to be
 * captured from inside the signal handler. The handler prints the faulting
 * RIP and the load base of the preloaded syscall server, so the Catch2
 * driver can turn them into a source line with addr2line; every write is
 * a raw write(2), safe inside a signal handler. */
/* A death by signal loses the stack, so the killing frame has to be
 * captured from inside the signal handler. The handler first writes the
 * signal and the faulting RIP with raw write(2) — async-signal-safe and
 * independent of any later step — and only then enriches the line with the
 * load base of the preloaded syscall server. A crash whose cause also
 * breaks stdio or the heap (the exit-path teardown race) must still emit
 * the first line, so nothing that can fault may run before the write. */
static void
crash_handler(int sig, siginfo_t *info __attribute__((unused)), void *uctx)
{
	ucontext_t *uc = (ucontext_t *)uctx;
	unsigned long rip = uc->uc_mcontext.gregs[REG_RIP];
	char buf[128];
	int n = snprintf(buf, sizeof(buf), "crash_sig=%d crash_rip=0x%lx\n",
			 sig, rip);
	if (n > 0) {
		size_t off = 0;
		while (off < (size_t)n) {
			ssize_t written =
				write(STDOUT_FILENO, buf + off, (size_t)n - off);
			if (written < 0) {
				if (errno == EINTR)
					continue;
				break;
			}
			off += (size_t)written;
		}
	}
	/* The maps walk needs stdio and heap; if either is already broken by
	 * the crash it must not stop the exit-code report below. */
	unsigned long server_base = 0;
	FILE *maps = fopen("/proc/self/maps", "re");
	if (maps) {
		char line[512];
		while (fgets(line, sizeof(line), maps) != NULL) {
			if (strstr(line, "libbpftime-syscall-server") == NULL)
				continue;
			unsigned long from = 0;
			if (sscanf(line, "%lx-", &from) == 1)
				server_base = from;
			break;
		}
		fclose(maps);
	}
	if (server_base != 0) {
		int m = snprintf(buf, sizeof(buf), "crash_base=0x%lx\n",
				 server_base);
		if (m > 0)
			(void)write(STDOUT_FILENO, buf, (size_t)m);
	}
	_exit(128 + sig);
}

static void
install_crash_handler(void)
{
	struct sigaction sa;
	memset(&sa, 0, sizeof(sa));
	sa.sa_sigaction = crash_handler;
	sa.sa_flags = SA_SIGINFO;
	sigemptyset(&sa.sa_mask);
	sigaction(SIGSEGV, &sa, NULL);
	sigaction(SIGBUS, &sa, NULL);
	sigaction(SIGABRT, &sa, NULL);
	sigaction(SIGFPE, &sa, NULL);
	sigaction(SIGILL, &sa, NULL);
}

static long
raw_syscall(long nr, long a1, long a2, long a3, long a4, long a5, long a6)
{
	long ret;
	register long r10 __asm__("r10") = a4;
	register long r8 __asm__("r8") = a5;
	register long r9 __asm__("r9") = a6;
	__asm__ volatile("syscall"
			 : "=a"(ret)
			 : "a"(nr), "D"(a1), "S"(a2), "d"(a3), "r"(r10),
			   "r"(r8), "r"(r9)
			 : "rcx", "r11", "memory");
	if ((unsigned long)ret > -4096UL) {
		errno = (int)-ret;
		return -1;
	}
	return ret;
}

static int
bpf_map_create(enum bpf_map_type type, uint32_t key_size,
	       uint32_t value_size, uint32_t max_entries)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_type = type;
	attr.key_size = key_size;
	attr.value_size = value_size;
	attr.max_entries = max_entries;
	return (int)raw_syscall(__NR_bpf, BPF_MAP_CREATE, (long)&attr,
				sizeof(attr), 0, 0, 0);
}

static int
bpf_map_update(int fd, const void *key, const void *value)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (long)(uintptr_t)key;
	attr.value = (long)(uintptr_t)value;
	return (int)raw_syscall(__NR_bpf, BPF_MAP_UPDATE_ELEM, (long)&attr,
				sizeof(attr), 0, 0, 0);
}

static int
bpf_map_lookup(int fd, const void *key, void *value)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (long)(uintptr_t)key;
	attr.value = (long)(uintptr_t)value;
	return (int)raw_syscall(__NR_bpf, BPF_MAP_LOOKUP_ELEM, (long)&attr,
				sizeof(attr), 0, 0, 0);
}

static int failures = 0;

static void
report(const char *name, int ok, int err)
{
	if (!ok)
		failures++;
	printf("check=%s=%d errno=%d\n", name, ok ? 0 : 1, err);
}

/* Mode 2 means SECCOMP_MODE_FILTER is active for this process. */
static void
report_seccomp_mode(void)
{
	FILE *status = fopen("/proc/self/status", "re");
	if (status == NULL) {
		report("seccomp_mode", 0, errno);
		return;
	}
	char line[256];
	int mode = -1;
	while (fgets(line, sizeof(line), status) != NULL) {
		if (sscanf(line, "Seccomp:\t%d", &mode) == 1)
			break;
	}
	fclose(status);
	report("seccomp_mode", mode == 2, mode < 0 ? ENODATA : mode);
}

static int worker_epfd;

static void *
passthrough_worker(void *arg)
{
	long tid = (long)arg;
	struct epoll_event ev[2];
	for (int i = 0; i < 40; i++) {
		char path[96];
		snprintf(path, sizeof(path), "/tmp/bpftime_fp_%ld_%ld_%d",
			 (long)getpid(), tid, i);
		int fd = (int)raw_syscall(__NR_openat, AT_FDCWD, (long)path,
					  O_CREAT | O_RDWR | O_EXCL, 0600, 0, 0);
		if (fd < 0 || raw_syscall(__NR_close, fd, 0, 0, 0, 0, 0) != 0 ||
		    raw_syscall(__NR_unlinkat, AT_FDCWD, (long)path, 0, 0, 0, 0) != 0 ||
		    raw_syscall(__NR_epoll_pwait, worker_epfd, (long)ev, 2, 1, 0, 0) != 0)
			return (void *)1;
	}
	return NULL;
}

static int indefinite_wait_epfd;
static volatile int indefinite_wait_stop;

static void *
indefinite_waiter(void *arg)
{
	(void)arg;
	struct epoll_event ev[2];
	while (!indefinite_wait_stop) {
		long rc = raw_syscall(__NR_epoll_pwait, indefinite_wait_epfd,
				      (long)ev, 2, -1, 0, 0);
		/* A yielded worker reports EINTR while another notification
		 * is being served; retry the wait. */
		if (rc == -1 && errno == EINTR)
			continue;
	}
	return NULL;
}

int
main(int argc, char **argv)
{
	/* Output goes into a pipe, which makes stdout fully buffered; a
	 * death by signal would lose every printed check. Line-buffering
	 * keeps each check visible up to the point of death. */
	install_crash_handler();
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
				else raw_syscall(__NR_close, native, 0, 0, 0, 0, 0);
				if (redirected >= 0) close(redirected);
			}
		}
		report("tracefs_syscall_native_write", ok, errno);
		printf("SUMMARY failures=%d\n", failures);
		return failures == 0 ? 0 : 1;
	}
	report_seccomp_mode();

	/* The same raw prlimit64 used by Go's MEMLOCK setup must succeed
	 * without granting the process additional real locked memory. */
	{
		struct rlimit bound = { 65536, 65536 }, old = { 0, 0 };
		struct rlimit unlimited = { RLIM_INFINITY, RLIM_INFINITY };
		struct rlimit invalid = { 2, 1 };
		long r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				     (long)&bound, 0, 0, 0);
		report("memlock_bound", r == 0, errno);
		errno = E2BIG;
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				(long)&unlimited, (long)&old, 0, 0);
		report("memlock_raise", r == 0 && errno == E2BIG &&
		       old.rlim_cur == bound.rlim_cur &&
		       old.rlim_max == bound.rlim_max, errno);
		r = raw_syscall(__NR_prlimit64, getpid(), RLIMIT_MEMLOCK,
				(long)&unlimited, 0, 0, 0);
		report("memlock_self_pid", r == 0, errno);
		old = unlimited;
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				(long)&old, (long)&old, 0, 0);
		report("memlock_alias", r == 0 &&
		       old.rlim_cur == bound.rlim_cur &&
		       old.rlim_max == bound.rlim_max, errno);
		r = raw_syscall(__NR_setrlimit, RLIMIT_MEMLOCK,
				(long)&unlimited, 0, 0, 0, 0);
		report("memlock_setrlimit", r == 0, errno);
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				0, (long)&old, 0, 0);
		report("memlock_physical_limit", r == 0 &&
		       old.rlim_cur == bound.rlim_cur &&
		       old.rlim_max == bound.rlim_max, errno);
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				(long)&invalid, 0, 0, 0);
		report("memlock_invalid_range", r == -1 && errno == EINVAL, errno);
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK, 1, 0, 0, 0);
		report("memlock_bad_new", r == -1 && errno == EFAULT, errno);
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				(long)&unlimited, 1, 0, 0);
		report("memlock_bad_old", r == -1 && errno == EFAULT, errno);
		r = raw_syscall(__NR_prlimit64, 0, RLIMIT_NOFILE,
				(long)&unlimited, 0, 0, 0);
		report("nofile_raise_denied", r == -1 && errno == EPERM, errno);
	}

	/* Anonymous mmap/munmap: allowed directly in-kernel. */
	{
		void *p = (void *)raw_syscall(
			__NR_mmap, 0, 4096, PROT_READ | PROT_WRITE,
			MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		int ok = p != MAP_FAILED;
		if (ok) {
			memset(p, 0xA5, 4096);
			ok = ((unsigned char *)p)[1023] == 0xA5;
			long r = raw_syscall(__NR_munmap, (long)p, 4096, 0, 0,
					     0, 0);
			ok = ok && r == 0;
		}
		report("anon_mmap_munmap", ok, errno);
	}

	/* mremap is no longer trapped (no emulated handler): kernel handles
	 * it and the relocated contents must survive. */
	{
		void *p = (void *)raw_syscall(
			__NR_mmap, 0, 4096, PROT_READ | PROT_WRITE,
			MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		int ok = p != MAP_FAILED;
		if (ok) {
			((unsigned char *)p)[0] = 0x5A;
			void *q = (void *)raw_syscall(
				__NR_mremap, (long)p, 4096, 8192,
				MREMAP_MAYMOVE, 0, 0);
			ok = q != MAP_FAILED &&
			     ((unsigned char *)q)[0] == 0x5A;
			if (q != MAP_FAILED)
				raw_syscall(__NR_munmap, (long)q, 8192, 0, 0,
					    0, 0);
			else
				raw_syscall(__NR_munmap, (long)p, 4096, 0, 0,
					    0, 0);
		}
		report("mremap", ok, errno);
	}

	/* brk left the filter: a raw brk(0)/brk(same) round trip runs in the
	 * kernel, and ordinary malloc/free must keep working. */
	{
		long current = raw_syscall(__NR_brk, 0, 0, 0, 0, 0, 0);
		long again = raw_syscall(__NR_brk, current, 0, 0, 0, 0, 0);
		report("brk_raw", current > 0 && again == current, errno);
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
		report("brk_malloc", ok, errno);
	}

	int pipefds[2];
	if (pipe(pipefds) != 0) {
		report("pipe_setup", 0, errno);
		return 1;
	}

	/* F_GETFL/F_SETFL: non-DUPFD fcntls run in-kernel. */
	{
		long fl = raw_syscall(__NR_fcntl, pipefds[0], F_GETFL, 0, 0, 0,
				      0);
		int ok = fl >= 0;
		if (ok) {
			long r = raw_syscall(__NR_fcntl, pipefds[0], F_SETFL,
					     fl | O_NONBLOCK, 0, 0, 0);
			ok = r == 0;
			fl = raw_syscall(__NR_fcntl, pipefds[0], F_GETFL, 0,
					 0, 0, 0);
			ok = ok && fl >= 0 && (fl & O_NONBLOCK);
			raw_syscall(__NR_fcntl, pipefds[0], F_SETFL,
				    fl & ~O_NONBLOCK, 0, 0, 0);
		}
		report("fcntl_getfl_setfl", ok, errno);
	}

	/* FIONREAD on a pipe is a non-perf ioctl type: in-kernel. */
	{
		const char msg[7] = "abcdefg";
		ssize_t written = write(pipefds[1], msg, sizeof(msg));
		int ready = -1;
		long r = raw_syscall(__NR_ioctl, pipefds[0], FIONREAD,
				      (long)&ready, 0, 0, 0);
		report("ioctl_fionread",
		       written == (ssize_t)sizeof(msg) && r == 0 &&
			       ready == (int)sizeof(msg),
		       errno);
	}

	/* A BPF map comes from the emulated bpf() trap; its fd is a fake
	 * kernel fd. Successful creation proves the filter is installed and
	 * delivering notifications. */
	int map_fd = bpf_map_create(BPF_MAP_TYPE_HASH, sizeof(uint32_t),
				    sizeof(uint64_t), 8);
	report("bpf_map_create", map_fd >= 0, map_fd < 0 ? errno : 0);
	if (map_fd >= 0) {
		/* F_DUPFD_CLOEXEC must still trap: handle_fcntl registers the
		 * new fd as a bpftime map fd, so map operations on it work. */
		int dup_fd = (int)raw_syscall(__NR_fcntl, map_fd,
					      F_DUPFD_CLOEXEC, 3, 0, 0, 0);
		int cloexec = dup_fd >= 0 &&
			      (fcntl(dup_fd, F_GETFD) & FD_CLOEXEC);
		uint32_t key = 7;
		uint64_t value = 0x1122334455667788ULL;
		uint64_t seen = 0;
		int updated = bpf_map_update(dup_fd, &key, &value);
		int looked_up = bpf_map_lookup(dup_fd, &key, &seen);
		report("fcntl_dupfd_cloexec_map",
		       dup_fd >= 0 && cloexec && updated == 0 &&
			       looked_up == 0 && seen == value,
		       errno);
		if (dup_fd >= 0)
			close(dup_fd);

		/* A forked child inherits the seccomp USER_NOTIF filter (as Go
		 * forkAndExecInChild does before execve). Closing map_fd in
		 * the child must run in-kernel for the child only and must NOT
		 * destroy the parent's emulated map_fd. */
		{
			int gate[2];
			if (pipe(gate) != 0)
				_exit(3);
			pid_t child = fork();
			int fork_ok = 0;
			if (child == 0) {
				char byte;
				raw_syscall(__NR_close, gate[1], 0, 0, 0, 0, 0);
				if (raw_syscall(__NR_read, gate[0], (long)&byte,
						1, 0, 0, 0) != 1)
					_exit(4);
				long rc = raw_syscall(__NR_close, map_fd, 0, 0,
						      0, 0, 0);
				if (rc == 0) {
					/* raw_syscall() maps every error to -1
					 * and sets errno, so the kernel's
					 * -EBADF surfaces as errno here. */
					long fl = raw_syscall(__NR_fcntl,
							      map_fd, F_GETFD,
							      0, 0, 0, 0);
					_exit(fl == -1 && errno == EBADF ? 0 : 2);
				}
				/* Pre-5.5 kernels lack FLAG_CONTINUE and
				 * return -ENOSYS without mutating parent fds
				 * (again as -1 plus errno). */
				_exit(rc == -1 && errno == ENOSYS ? 0 : 1);
			}
			if (child > 0) {
				struct rlimit unlimited = { RLIM_INFINITY, RLIM_INFINITY };
				long r = raw_syscall(__NR_prlimit64, child, RLIMIT_MEMLOCK,
						     (long)&unlimited, 0, 0, 0);
				report("memlock_foreign_pid", r == -1 && errno == EPERM, errno);
				raw_syscall(__NR_write, gate[1], (long)"x", 1, 0, 0, 0);
				int wstatus = 0;
				while (waitpid(child, &wstatus, 0) < 0 &&
				       errno == EINTR) {
				}
				uint64_t after_fork = 0;
				fork_ok = WIFEXITED(wstatus) &&
					  WEXITSTATUS(wstatus) == 0 &&
					  bpf_map_lookup(map_fd, &key,
							 &after_fork) == 0 &&
					  after_fork == value;
			}
			raw_syscall(__NR_close, gate[0], 0, 0, 0, 0, 0);
			raw_syscall(__NR_close, gate[1], 0, 0, 0, 0, 0);
			report("fork_child_close_passthrough", fork_ok, errno);
		}

		/* Ringbuf map fd mmap must trap and return the emulated
		 * consumer page; a kernel mmap on the /dev/null-backed fake
		 * fd would fail with ENODEV. */
		const uint32_t ring_size = 256U * 1024U;
		int rb_fd = bpf_map_create(BPF_MAP_TYPE_RINGBUF, 0, 0,
					   ring_size);
		int mmap_ok = 0;
		if (rb_fd >= 0) {
			void *page = (void *)raw_syscall(
				__NR_mmap, 0, ring_size,
				PROT_READ | PROT_WRITE, MAP_SHARED, rb_fd, 0);
			if (page != MAP_FAILED) {
				mmap_ok = 1;
				long unmap_rc = raw_syscall(
					__NR_munmap, (long)page, ring_size, 0,
					0, 0, 0);
				volatile unsigned long probe =
					*(volatile unsigned long *)page;
				(void)probe;
				mmap_ok = unmap_rc == 0;
			}
			close(rb_fd);
		}
		report("mmap_ringbuf_map", mmap_ok, errno);
		close(map_fd);
	}

	/* Software perf event fd: PERF_EVENT_IOC_ENABLE has type '$' (0x24)
	 * and must trap; the emulated enable returns 0 where a kernel ioctl
	 * on the fake fd would return ENOTTY. */
	{
		struct perf_event_attr attr;
		memset(&attr, 0, sizeof(attr));
		attr.type = PERF_TYPE_SOFTWARE;
		attr.size = sizeof(attr);
		attr.config = PERF_COUNT_SW_CPU_CLOCK;
		int perf_fd = (int)raw_syscall(__NR_perf_event_open,
					       (long)&attr, -1, 0, -1, 0, 0);
		int ok = perf_fd >= 0;
		if (ok) {
			long enabled = raw_syscall(__NR_ioctl, perf_fd,
						   PERF_EVENT_IOC_ENABLE, 0, 0,
						   0, 0);
			long disabled = raw_syscall(__NR_ioctl, perf_fd,
						    PERF_EVENT_IOC_DISABLE, 0,
						    0, 0, 0);
			ok = enabled == 0 && disabled == 0;
			close(perf_fd);
		}
		report("ioctl_perf_event_enable", ok, errno);
	}

	{
		struct rlimit lim = { RLIM_INFINITY, RLIM_INFINITY };
		struct rlimit old = { 0xdeadbeefUL, 0xdeadbeefUL };
		long rc = raw_syscall(__NR_prlimit64, 0, RLIMIT_MEMLOCK,
				      (long)&lim, (long)&old, 0, 0);
		report("prlimit_memlock",
		       rc == 0 && old.rlim_cur != 0xdeadbeefUL, errno);
	}
	/* Pool starvation guard: eight indefinite epoll waits pin every
	 * seccomp notification worker. A ninth notification (the bpf()
	 * below) must still be served. Each sliced wait peeks the listener
	 * between 1 ms slices and yields with EINTR when work is queued, so
	 * one waiter frees a worker; without the yield this bpf() would hang
	 * until an event arrived. */
	{
		enum { WAITER_COUNT = 8 };
		indefinite_wait_epfd =
			(int)raw_syscall(__NR_epoll_create1, 0, 0, 0, 0, 0, 0);
		int wakefd = eventfd(0, EFD_CLOEXEC);
		int yield_ok = indefinite_wait_epfd >= 0 && wakefd >= 0;
		pthread_t waiters[WAITER_COUNT];
		struct epoll_event registered = {
			.events = EPOLLIN,
			.data.fd = wakefd,
		};
		if (yield_ok &&
		    epoll_ctl(indefinite_wait_epfd, EPOLL_CTL_ADD, wakefd,
			      &registered) != 0)
			yield_ok = 0;
		int started = 0;
		for (int t = 0; yield_ok && t < WAITER_COUNT; t++) {
			if (pthread_create(&waiters[t], NULL,
					   indefinite_waiter, NULL) == 0)
				started++;
			else
				yield_ok = 0;
		}
		if (yield_ok) {
			/* Let every waiter enter and pin a worker. */
			usleep(300 * 1000);
			struct timespec deadline;
			clock_gettime(CLOCK_MONOTONIC, &deadline);
			deadline.tv_sec += 10;
			int ninth_fd = bpf_map_create(BPF_MAP_TYPE_HASH,
						     sizeof(uint32_t),
						     sizeof(uint64_t), 4);
			struct timespec now;
			clock_gettime(CLOCK_MONOTONIC, &now);
			int in_time = now.tv_sec < deadline.tv_sec ||
					  (now.tv_sec == deadline.tv_sec &&
					   now.tv_nsec <= deadline.tv_nsec);
			yield_ok = ninth_fd >= 0 && in_time;
			if (ninth_fd >= 0)
				close(ninth_fd);
		}
		indefinite_wait_stop = 1;
		if (wakefd >= 0) {
			uint64_t one = 1;
			ssize_t wr = write(wakefd, &one, sizeof(one));
			(void)wr;
		}
		for (int t = 0; t < started; t++) {
			void *rv = (void *)1;
			if (pthread_join(waiters[t], &rv) != 0 || rv != NULL)
				yield_ok = 0;
		}
		if (wakefd >= 0)
			close(wakefd);
		if (indefinite_wait_epfd >= 0)
			raw_syscall(__NR_close, indefinite_wait_epfd, 0, 0, 0, 0,
				    0);
		report("epoll_waiter_yield", yield_ok, errno);
	}
	{
		worker_epfd = (int)raw_syscall(__NR_epoll_create1, 0, 0, 0, 0, 0, 0);
		pthread_t th[4];
		int ok = worker_epfd >= 0;
		int started = 0;
		for (long t = 0; ok && t < 4; t++) {
			if (pthread_create(&th[t], NULL, passthrough_worker,
					   (void *)t) == 0)
				started++;
			else
				ok = 0;
		}
		for (int t = 0; t < started; t++) {
			void *rv = (void *)1;
			if (pthread_join(th[t], &rv) != 0 || rv != NULL)
				ok = 0;
		}
		if (worker_epfd >= 0)
			ok = ok && raw_syscall(__NR_close, worker_epfd, 0, 0, 0, 0, 0) == 0;
		report("native_passthrough_workers", ok, errno);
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
int
main(void)
{
	printf("SUMMARY skipped=1\n");
	return 0;
}
#endif
