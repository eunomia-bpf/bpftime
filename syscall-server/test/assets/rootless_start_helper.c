/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * Helper for the rootless seccomp constructor tests. It reports the
 * Seccomp and Seccomp_filters fields of /proc/self/status so the parent test can observe whether
 * a seccomp filter is actually installed in the process.
 *
 * Two build modes:
 *  - BPFTIME_CUSTOM_START: provide our own _start and never call glibc
 *    __libc_start_main, mirroring runtimes such as Go whose rt0 entry takes
 *    over startup. Every kernel operation uses a raw syscall instruction
 *    rather than a libc wrapper, again like Go: libc symbols interposed by
 *    an LD_PRELOAD library cannot intercept raw instructions, so this path
 *    exercises the dynamic-loader constructor and the seccomp USER_NOTIF
 *    filter without ever entering glibc startup.
 *  - default: an ordinary glibc main() program.
 */
#define _GNU_SOURCE
#include <fcntl.h>
#include <sys/syscall.h>
#include <unistd.h>

#ifdef BPFTIME_CUSTOM_START
#include "raw_syscall.h"
#define status_call kernel_call
#else
#define status_call syscall
#endif

// Use the same status snapshot and field selection in both startup modes.
static int report_status(void)
{
	char buf[4096];
	long fd = status_call(SYS_openat, AT_FDCWD, (long)"/proc/self/status", O_RDONLY, 0, 0, 0);
	if (fd < 0)
		return 3;
	long n = status_call(SYS_read, fd, (long)buf, sizeof(buf) - 1, 0, 0, 0);
	if (n <= 0)
		return 4;

	buf[n] = '\n';
	int found = 0;
	for (long start = 0, end; start < n; start = end + 1) {
		end = start;
		while (buf[end] != '\n')
			end++;

		long j = 0;
		while (j < 7 && buf[start + j] == "Seccomp"[j])
			j++;
		if (j == 7) {
			status_call(SYS_write, STDOUT_FILENO, (long)&buf[start],
				    end - start + 1, 0, 0, 0);
			found = 1;
		}
	}
	return found ? 0 : 5;
}

#ifdef BPFTIME_CUSTOM_START

/* Freestanding entry: the dynamic loader still runs LD_PRELOAD constructors
 * before transferring here, but glibc __libc_start_main is never invoked. */
void _start(void)
{
	kernel_call(SYS_exit_group, report_status(), 0, 0, 0, 0, 0);
}

#else

#include <dlfcn.h>
#include <linux/seccomp.h>
#include <stdlib.h>
#include <pthread.h>
#include "map_test.h"

static pthread_barrier_t ready;
static int map_fd, alias;
static int (*server_dup)(int);

static void *early_dup(void *unused)
{
	(void)unused;
	pthread_barrier_wait(&ready);
	/* The kernel validates the listener + TSYNC + TSYNC_ESRCH flags
	 * before reading the program. Only old kernels return EINVAL. */
	if (!FAILED_WITH(syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, 0x19, NULL), EINVAL)) {
		/* RTLD_LOCAL leaves syscall() bound to libc. Only the listener
		 * can read the emulated array behind this /dev/null descriptor. */
		uint32_t key = 0;
		uint64_t value = 1;
		if (map_lookup(map_fd, &key, &value) || value != 0)
			return (void *)(intptr_t)1;
	}
	alias = server_dup(map_fd);
	return NULL;
}

static void *create_map(void *unused)
{
	(void)unused;
	int fd = u64_array(1);
	if (fd < 0)
		return (void *)(intptr_t)1;
	close(fd);
	return NULL;
}

static int inject(const char *path)
{
	int enable = getenv("BPFTIME_GO_SECCOMP") != NULL;
	unsetenv("BPFTIME_GO_SECCOMP");
	void *server = dlopen(path, RTLD_NOW | RTLD_NODELETE);
	REQUIRE(server, 6);
	void (*entry)(const char *, int *) = dlsym(server, "bpftime_syscall_server_main");
	REQUIRE(entry, 7);

	pthread_t early;
	if (enable) {
		alarm(10);
		server_dup = dlsym(server, "dup");
		REQUIRE(server_dup && !pthread_barrier_init(&ready, NULL, 2), 11);
		REQUIRE(!pthread_create(&early, NULL, early_dup, NULL), 11);
		setenv("BPFTIME_GO_SECCOMP", "1", 1);
	}
	int resident = 0;
	entry("", &resident);
	REQUIRE(resident == 1, 8);

	if (enable) {
		/* Both copies must be usable after the original closes. */
		map_fd = u64_array(1);
		pthread_barrier_wait(&ready);
		int copy = server_dup(map_fd);
		void *result = NULL;
		REQUIRE(!pthread_join(early, &result) && !result && !close(map_fd), 9);
		uint32_t key = 0;
		uint64_t value = 42, seen = 0;
		REQUIRE(!map_update(alias, &key, &value, BPF_ANY), 12);
		REQUIRE(!map_lookup(copy, &key, &seen) && seen == value, 12);
		REQUIRE(!close(alias) && !close(copy), 12);

		pthread_t thread;
		REQUIRE(!pthread_create(&thread, NULL, create_map, NULL), 10);
		REQUIRE(!pthread_join(thread, &result) && !result, 10);
	}
	dlclose(server);
	return 0;
}

int main(int argc, char **argv)
{
	int error = argc == 3 && !strcmp(argv[1], "inject") ? inject(argv[2]) : 0;
	/* Like Go, skip glibc teardown while detached seccomp workers
	 * still use the context. This tests startup only. */
	_exit(error ? error : report_status());
}

#endif
