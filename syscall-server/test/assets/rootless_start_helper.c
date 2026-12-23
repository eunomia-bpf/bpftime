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

#if defined(BPFTIME_CUSTOM_START)

#include "raw_syscall.h"

static void raw_exit(int code)
{
	kernel_call(SYS_exit_group, code, 0, 0, 0, 0, 0);
}

/* Freestanding entry: the dynamic loader still runs LD_PRELOAD constructors
 * before transferring here, but glibc __libc_start_main is never invoked. */
void
_start(void)
{
	char buf[4096];
	long fd = kernel_call(SYS_openat, AT_FDCWD, (long)"/proc/self/status",
			      O_RDONLY, 0, 0, 0);
	if (fd < 0)
		raw_exit(3);
	long n = kernel_call(SYS_read, fd, (long)buf, sizeof(buf) - 1, 0, 0, 0);
	if (n <= 0)
		raw_exit(4);
	buf[n] = '\0';

	static const char needle[] = "Seccomp";
	int found = 0;
	for (long start = 0, end; start < n; start = end + 1) {
		end = start;
		while (end < n && buf[end] != '\n')
			end++;
		long j = 0;
		while (start + j < end && needle[j] && buf[start + j] == needle[j])
			j++;
		if (!needle[j]) {
			buf[end] = '\n';
			kernel_call(SYS_write, STDOUT_FILENO, (long)&buf[start],
				    end - start + 1, 0, 0, 0);
			found = 1;
		}
	}
	raw_exit(found ? 0 : 5);
}

#else

#include <stdio.h>
#include <dlfcn.h>
#include <stdlib.h>
#include <stdint.h>
#include <pthread.h>
#include "preload_test.h"
#include "map_test.h"

static pthread_barrier_t ready;
static int map_fd, alias;
static int (*server_dup)(int);

static void *early_dup(void *unused)
{
	(void)unused;
	pthread_barrier_wait(&ready);
	alias = server_dup(map_fd);
	return NULL;
}

static void *create_map(void *unused)
{
	(void)unused;
	int fd = map_create(BPF_MAP_TYPE_ARRAY, 4, 8, 1, 0);
	if (fd < 0)
		return (void *)(intptr_t)1;
	close(fd);
	return NULL;
}

int
main(int argc, char **argv)
{
	if (argc == 3 && strcmp(argv[1], "inject") == 0) {
		int enable = getenv("BPFTIME_GO_SECCOMP") != NULL;
		unsetenv("BPFTIME_GO_SECCOMP");
		void *server = dlopen(argv[2], RTLD_NOW | RTLD_NODELETE);
		if (!server)
			_exit(6);
		void (*entry)(const char *, int *) =
			dlsym(server, "bpftime_syscall_server_main");
		if (!entry)
			_exit(7);
		pthread_t early;
		if (enable) {
			server_dup = dlsym(server, "dup");
			if (!server_dup || pthread_barrier_init(&ready, NULL, 2) ||
			    pthread_create(&early, NULL, early_dup, NULL))
				_exit(11);
			setenv("BPFTIME_GO_SECCOMP", "1", 1);
		}
		int resident = 0;
		entry("", &resident);
		if (resident != 1)
			_exit(8);
		if (enable) {
			pthread_t thread;
			void *result = NULL;
			/* The early thread has no filter. Both copies must be usable
			 * through the notification worker after the original closes. */
			map_fd = map_create(BPF_MAP_TYPE_ARRAY, 4, 8, 1, 0);
			pthread_barrier_wait(&ready);
			int copy = server_dup(map_fd);
			if (pthread_join(early, NULL) || close(map_fd))
				_exit(9);
			uint32_t key = 0;
			uint64_t value = 42, seen = 0;
			if (map_update(alias, &key, &value, BPF_ANY) ||
			    map_lookup(copy, &key, &seen) || seen != value ||
			    close(alias) || close(copy))
				_exit(12);
			if (pthread_create(&thread, NULL, create_map, NULL) ||
			    pthread_join(thread, &result) || result)
				_exit(10);
		}
		dlclose(server);
	}

	FILE *status = fopen("/proc/self/status", "r");
	if (status == NULL)
		_exit(3);
	char line[256];
	int found = 0;
	while (fgets(line, sizeof(line), status) != NULL) {
		if (strncmp(line, "Seccomp", 7) == 0) {
			fputs(line, stdout);
			found = 1;
		}
	}
	/* Like Go, skip glibc teardown while detached seccomp workers
	 * still use the context. This tests startup only. */
	if (found)
		fflush(stdout);
	_exit(found ? 0 : 5);
}

#endif
