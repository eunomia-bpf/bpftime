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
#include <linux/perf_event.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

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
static int trigger_synthetic_file_caching(void)
{
	int fd = open("/sys/bus/event_source/devices/uprobe/type",
		      O_RDONLY | O_CLOEXEC, 0);
	if (fd < 0) {
		perror("open");
		return 11;
	}
	if (!fd_is_cached_synthetic_file(fd)) {
		close(fd);
		return 12;
	}
	if ((fcntl(fd, F_GETFD) & FD_CLOEXEC) == 0) {
		close(fd);
		return 13;
	}
	char buf[64];
	if (read(fd, buf, sizeof(buf)) < 0) {
		perror("read");
		close(fd);
		return 14;
	}
	close(fd);
	FILE *fp = fopen("/sys/bus/event_source/devices/uprobe/format/retprobe",
			 "re");
	if (fp == NULL) {
		perror("fopen");
		return 15;
	}
	fd = fileno(fp);
	if (!fd_is_cached_synthetic_file(fd)) {
		fclose(fp);
		return 16;
	}
	if ((fcntl(fd, F_GETFD) & FD_CLOEXEC) == 0) {
		fclose(fp);
		return 17;
	}
	if (fgets(buf, sizeof(buf), fp) == NULL && ferror(fp)) {
		perror("fgets");
		fclose(fp);
		return 18;
	}
	fclose(fp);
	// LFS callers such as libbpf use the 64-bit names.
	fd = open64("/sys/bus/event_source/devices/uprobe/type",
		    O_RDONLY | O_CLOEXEC);
	if (fd < 0 || !fd_is_cached_synthetic_file(fd))
		return 19;
	close(fd);
	fd = openat64(AT_FDCWD, "/sys/bus/event_source/devices/uprobe/type",
		      O_RDONLY | O_CLOEXEC);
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
	struct perf_event_attr dummy;
	memset(&dummy, 0, sizeof(dummy));
	dummy.type = PERF_TYPE_SOFTWARE;
	dummy.size = sizeof(dummy);
	dummy.config = PERF_COUNT_SW_DUMMY;
	dummy.ksymbol = 1;
	int dummy_fd = syscall(__NR_perf_event_open, &dummy, -1, 0, -1, 0);
	if (dummy_fd >= 0) {
		if (fd_is_eventfd(dummy_fd)) {
			close(dummy_fd);
			return 21;
		}
		close(dummy_fd);
	}
	struct perf_event_attr bpf_out;
	memset(&bpf_out, 0, sizeof(bpf_out));
	bpf_out.type = PERF_TYPE_SOFTWARE;
	bpf_out.size = sizeof(bpf_out);
	bpf_out.config = PERF_COUNT_SW_BPF_OUTPUT;
	bpf_out.sample_type = PERF_SAMPLE_RAW;
	int out_fd = syscall(__NR_perf_event_open, &bpf_out, -1, 0, -1, 0);
	if (out_fd < 0)
		return 22;
	int ok = fd_is_eventfd(out_fd);
	close(out_fd);
	return ok ? 0 : 23;
}
static int trigger_perf_mmap(void)
{
	struct perf_event_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.type = PERF_TYPE_SOFTWARE;
	attr.size = sizeof(attr);
	attr.config = PERF_COUNT_SW_CPU_CLOCK;
	attr.sample_type = PERF_SAMPLE_RAW;
	int fd = syscall(__NR_perf_event_open, &attr, -1, 0, -1, 0);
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
		agent_ipc("refresh ", response, sizeof(response));
		if (!result && strcmp(response, "ok\n") != 0)
			result = 11;
		agent_ipc("detach", response, sizeof(response));
		if (!result && strcmp(response, "ok\n") != 0)
			result = 7;
	}
	return result;
}
static int detach_wait(void)
{
	char response[32], byte;
	if (agent_ipc("detach", response, sizeof(response)) != 1 ||
	    strcmp(response, "ok\n") || write(1, "x", 1) != 1)
		return 1;
	ssize_t n = read(0, &byte, 1);
	if (n == 0)
		return 0;
	return n != 1 || agent_ipc("refresh ", response, sizeof(response)) != 1 ||
	       strcmp(response, "ok\n");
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
struct subcmd {
	const char *name;
	int (*run)(void);
};
int main(int argc, char **argv)
{
	if (argc != 2)
		return 64;
	static const struct subcmd commands[] = {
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
	for (size_t i = 0; i < sizeof(commands) / sizeof(commands[0]); ++i)
		if (strcmp(argv[1], commands[i].name) == 0)
			return commands[i].run();
	return 64;
}
