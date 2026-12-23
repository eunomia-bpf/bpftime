/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <dirent.h>
#include <stddef.h>
#include <sys/socket.h>
#include <sys/file.h>
#include <sys/un.h>
#include <sys/time.h>
#include <errno.h>
#include <fcntl.h>
#include "preload_test.h"
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>

static int global_shm_exists(void)
{
	const char *shm_name = getenv("BPFTIME_GLOBAL_SHM_NAME");
	if (shm_name == NULL || shm_name[0] == '\0')
		return 0;
	char path[512];
	int written = snprintf(path, sizeof(path), "/dev/shm/%s", shm_name);
	return (written < 0 || (size_t)written >= sizeof(path)) ?
		       0 :
		       access(path, F_OK) == 0;
}
// Reads the /proc/self/fd symlink of `fd` into target (NUL-terminated).
static int read_fd_link(int fd, char *target, size_t cap)
{
	char proc_path[64];
	int written =
		snprintf(proc_path, sizeof(proc_path), "/proc/self/fd/%d", fd);
	if (written < 0 || (size_t)written >= sizeof(proc_path))
		return 0;
	ssize_t len = readlink(proc_path, target, cap - 1);
	if (len < 0) {
		perror("readlink");
		return 0;
	}
	target[len] = '\0';
	return 1;
}
// Synthetic files are materialized once as regular 0400 files in a private
// per-process directory.
static int fd_is_cached_synthetic_file(int fd)
{
	char target[PATH_MAX];
	if (!read_fd_link(fd, target, sizeof(target)))
		return 0;
	return strstr(target, "/bpftime-synthetic-fs-") != NULL &&
	       strstr(target, " (deleted)") == NULL;
}
// The interposer falls back to the host libc path when startup SHM allocation
// fails.
static int trigger_startup(void)
{
	int fd = open("/dev/null", O_RDONLY);
	if (fd < 0)
		return 101;
	char byte;
	if (read(fd, &byte, 0) != 0) {
		close(fd);
		return 102;
	}
	fd = syscall(__NR_memfd_create, "bpftime-shm-allocation-test", 0);
	if (fd < 0)
		return 104;
	close(fd);
	FILE *file = fopen("/dev/null", "r");
	if (file == NULL)
		return 103;
	fclose(file);
	return 100;
}
static int trigger_startup_ok(void)
{
	// The first successful open includes the console capability probe.
	errno = EDOM;
	int fd = open("/dev/null", O_RDONLY, 0);
	if (fd < 0)
		return 101;
	int open_errno = errno;
	if (close(fd) != 0 || open_errno != EDOM || errno != EDOM)
		return 106;
	return (getenv("BPFTIME_USED") == NULL || !global_shm_exists()) ? 102 :
									  0;
}
static int trigger_startup_wait(void)
{
	int err = trigger_startup_ok();
	if (err != 0)
		return err;
	const char *ready_file = getenv("BPFTIME_HELPER_READY_FILE"),
		   *release_file = getenv("BPFTIME_HELPER_RELEASE_FILE");
	if (ready_file == NULL || release_file == NULL)
		return 103;
	FILE *fp = fopen(ready_file, "w");
	if (fp == NULL) {
		perror("fopen ready");
		return 104;
	}
	fclose(fp);
	for (int i = 0; i < 3000; i++) {
		if (access(release_file, F_OK) == 0)
			return 0;
		usleep(10000);
	}
	return 105;
}
static int check_cached_fd(int fd, int uncached, int inherited)
{
	if (!fd_is_cached_synthetic_file(fd))
		return uncached;
	if ((fcntl(fd, F_GETFD) & FD_CLOEXEC) == 0)
		return inherited;
	return 0;
}

static int trigger_synthetic_file_caching(void)
{
	const char *type = "/sys/bus/event_source/devices/uprobe/type";
	int flags = O_RDONLY | O_CLOEXEC;
	char buf[64];
	int fd = open(type, flags, 0);
	if (fd < 0) {
		perror("open");
		return 11;
	}
	int error = check_cached_fd(fd, 12, 13);
	if (!error && read(fd, buf, sizeof(buf)) < 0) {
		perror("read");
		error = 14;
	}
	close(fd);
	if (error)
		return error;
	FILE *fp = fopen("/sys/bus/event_source/devices/uprobe/format/retprobe",
			 "re");
	if (fp == NULL) {
		perror("fopen");
		return 15;
	}
	error = check_cached_fd(fileno(fp), 16, 17);
	if (!error && !fgets(buf, sizeof(buf), fp) && ferror(fp)) {
		perror("fgets");
		error = 18;
	}
	fclose(fp);
	if (error)
		return error;
	// LFS callers such as libbpf use the 64-bit names.
	fd = open64(type, flags);
	if (fd < 0 || !fd_is_cached_synthetic_file(fd))
		return 19;
	close(fd);
	fd = openat64(AT_FDCWD, type, flags);
	if (fd < 0 || !fd_is_cached_synthetic_file(fd))
		return 20;
	close(fd);
	return 0;
}
static int fd_is_eventfd(int fd)
{
	char target[128];
	return read_fd_link(fd, target, sizeof(target)) &&
	       strcmp(target, "anon_inode:[eventfd]") == 0;
}
static int check_perf_dummy_passthrough(void)
{
	int dummy_fd = open_software_event((struct perf_event_attr){
		.config = PERF_COUNT_SW_DUMMY,
		.ksymbol = 1,
	});
	if (dummy_fd >= 0) {
		int emulated = fd_is_eventfd(dummy_fd);
		close(dummy_fd);
		if (emulated)
			return 21;
	}
	int out_fd = open_software_event((struct perf_event_attr){
		.config = PERF_COUNT_SW_BPF_OUTPUT,
		.sample_type = PERF_SAMPLE_RAW,
	});
	if (out_fd < 0)
		return 22;
	int ok = fd_is_eventfd(out_fd);
	close(out_fd);
	return ok ? 0 : 23;
}
static int trigger_perf_mmap(void)
{
	int fd = open_software_event((struct perf_event_attr){
		.config = PERF_COUNT_SW_CPU_CLOCK,
		.sample_type = PERF_SAMPLE_RAW,
	});
	if (fd < 0) {
		perror("perf_event_open");
		return 2;
	}
	size_t length = (size_t)getpagesize() + 8 * 1024 * 1024;
	/* The interposer must not leak the caller's stale errno on failure. */
	errno = E2BIG;
	void *buffer =
		mmap(NULL, length, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
	if (buffer != MAP_FAILED || errno != ENOMEM) {
		fprintf(stderr, "mmap=%p errno=%d\n", buffer, errno);
		return 3;
	}
	return 0;
}
static int check_sigusr1_default(void)
{
	struct sigaction action;
	return sigaction(SIGUSR1, NULL, &action) != 0 ?
		       105 :
		       (action.sa_handler == SIG_DFL ? 100 : 106);
}
static int check_agent_dlopen(void)
{
	const char *path = getenv("BPFTIME_TEST_AGENT_LIBRARY");
	if (path == NULL)
		return 107;
	/* Resolve every dependency now, as a profiler loading a tool would. */
	void *agent = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	if (agent == NULL) {
		fprintf(stderr, "dlopen agent: %s\n", dlerror());
		return 108;
	}
	if (dlsym(agent, "bpftime_agent_main") == NULL)
		return 109;
	if (check_sigusr1_default() != 100)
		return 110;
	if (dlclose(agent) != 0)
		return 111;
	return check_sigusr1_default();
}
static volatile sig_atomic_t host_signal_seen;
static void host_signal(int sig)
{
	host_signal_seen = sig;
}
__attribute__((constructor)) static void install_host_signal(void)
{
	if (getenv("BPFTIME_TEST_HOST_SIGNAL"))
		signal(SIGUSR1, host_signal);
}
static int agent_ipc(const char *req, char *resp, size_t cap)
{
	int fd = socket(AF_UNIX, SOCK_STREAM, 0);
	if (fd < 0)
		return -1;
	struct timeval timeout = { 2, 0 };
	setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));
	struct sockaddr_un addr = { .sun_family = AF_UNIX };
	int len = snprintf(addr.sun_path + 1, sizeof(addr.sun_path) - 1,
			   "bpftime-agent-%d", getpid());
	int connected =
		connect(fd, (struct sockaddr *)&addr,
			offsetof(struct sockaddr_un, sun_path) + 1 + len) == 0;
	memset(resp, 0, cap);
	if (connected && req &&
	    (send(fd, req, strlen(req), MSG_NOSIGNAL) != (ssize_t)strlen(req) ||
	     shutdown(fd, SHUT_WR) != 0 ||
	     recv(fd, resp, cap - 1, MSG_WAITALL) <= 0))
		resp[0] = '\0';
	close(fd);
	return connected;
}
static int agent_ok(const char *req)
{
	char response[32];
	return agent_ipc(req, response, sizeof(response)) == 1 &&
	       !strcmp(response, "ok\n");
}

static int check_agent_policy(void)
{
	if (getenv("BPFTIME_TEST_FRIDA")) {
		int resident = 0;
		void (*agent_main)(const char *, int *) =
			(void (*)(const char *, int *))dlsym(
				RTLD_DEFAULT, "bpftime_agent_main");
		if (!agent_main)
			return 8;
		agent_main("", &resident);
	}
	struct sigaction action;
	if (!getenv("BPFTIME_USED") || sigaction(SIGUSR1, NULL, &action) != 0 ||
	    action.sa_handler != (getenv("BPFTIME_TEST_HOST_SIGNAL") ?
					  host_signal :
					  SIG_DFL))
		return 1;
	if (getenv("BPFTIME_TEST_HOST_SIGNAL")) {
		raise(SIGUSR1);
		if (host_signal_seen != SIGUSR1)
			return 2;
	}
	const char *opt = getenv("BPFTIME_ENABLE_AGENT_IPC");
	int enabled = getenv("BPFTIME_TEST_FRIDA") ||
		      (opt && opt[0] && strcmp(opt, "0") != 0);
	DIR *tasks = opendir("/proc/self/task");
	if (!tasks)
		return 3;
	int threads = 0;
	struct dirent *entry;
	while ((entry = readdir(tasks)))
		if (entry->d_name[0] != '.')
			++threads;
	closedir(tasks);
	if (threads != 1 + enabled)
		return 4;
	char response[32];
	int connected = agent_ipc(NULL, response, sizeof(response));
	if (connected < 0)
		return 5;
	int result = connected != enabled;
	if (enabled && connected) {
		// A refresh fails open while a server holds the lifecycle lock,
		// then succeeds on release.
		char lock_path[PATH_MAX];
		snprintf(lock_path, sizeof(lock_path),
			 "/tmp/bpftime-shm-%s.lock",
			 getenv("BPFTIME_GLOBAL_SHM_NAME"));
		int lock_fd =
			open(lock_path, O_CREAT | O_RDWR | O_CLOEXEC, 0666);
		if (lock_fd < 0 || flock(lock_fd, LOCK_EX) != 0)
			result = 9;
		agent_ipc("refresh ", response, sizeof(response));
		if (!result && strncmp(response, "err refresh", 11) != 0)
			result = 10;
		if (lock_fd >= 0)
			close(lock_fd);
		if (!agent_ok("refresh ") && !result)
			result = 11;
		if (!agent_ok("detach") && !result)
			result = 7;
	}
	return result;
}
static int detach_wait(void)
{
	char byte;
	if (!agent_ok("detach") || write(1, "x", 1) != 1)
		return 1;
	ssize_t n = read(0, &byte, 1);
	if (n == 0)
		return 0;
	return n != 1 || !agent_ok("refresh ");
}
static int fork_wait(void)
{
	// Only the parent reads stdin until it exits and closes the pipe.
	int gate[2];
	char byte;
	if (pipe(gate))
		return 1;
	pid_t pid = fork();
	if (pid < 0)
		return 2;
	if (pid) {
		close(gate[0]);
		return read(0, &byte, 1) != 1;
	}
	close(gate[1]);
	pid = getpid();
	if (write(1, &pid, sizeof(pid)) != sizeof(pid) ||
	    read(gate[0], &byte, 1) != 0)
		_exit(3);
	_exit(read(0, &byte, 1) != 1 || write(1, &byte, 1) != 1);
}
int main(int argc, char **argv)
{
	static const struct test_case cases[] = {
		{ "agent-policy", check_agent_policy },
		{ "detach-wait", detach_wait },
		{ "fork-wait", fork_wait },
		{ "startup", trigger_startup },
		{ "startup-ok", trigger_startup_ok },
		{ "startup-wait", trigger_startup_wait },
		{ "synthetic-fs", trigger_synthetic_file_caching },
		{ "perf-mmap", trigger_perf_mmap },
		{ "perf-dummy", check_perf_dummy_passthrough },
		{ "check-sigusr1", check_sigusr1_default },
		{ "agent-dlopen", check_agent_dlopen },
	};
	return run_case(argc, argv, cases, ARRAY_SIZE(cases));
}
