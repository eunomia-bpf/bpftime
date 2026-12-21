// SPDX-License-Identifier: MIT
// Exercise the actual notifier with unavailable kernel operations supplied
// at the raw syscall boundary. Join detached workers between installations.
#include <catch2/catch_test_macros.hpp>
#include "../../tools/bpftimetool/log_output.hpp"
#include <atomic>
#include <fcntl.h>
#include <linux/audit.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

extern "C" {
bool bpftime_install_seccomp();
extern std::atomic<int> bpftime_seccomp_listener;
int __real_pthread_create(pthread_t *, const pthread_attr_t *,
			  void *(*)(void *), void *);
}

namespace {
std::vector<sock_filter> captured_filter;
std::vector<pthread_t> workers;
bool allow_install, fail_create, fail_write;
std::atomic<int> continued, redirected, native;
bool tracefs;
constexpr char event_path[] = "/sys/kernel/tracing/kprobe_events";
constexpr int modes[] = { O_RDONLY, O_WRONLY, O_RDWR,
                          O_RDONLY | O_TRUNC, O_RDONLY | O_CREAT };
#ifdef __x86_64__
constexpr auto native_arch = AUDIT_ARCH_X86_64;
#else
constexpr auto native_arch = AUDIT_ARCH_AARCH64;
#endif
bool install()
{
	bpftime_seccomp_listener = -1;
	continued = 0;
	const bool installed = bpftime_install_seccomp();
	for (auto tid : workers)
		pthread_join(tid, nullptr);
	workers.clear();
	return installed;
}
} // namespace

extern "C" int __wrap_pthread_create(pthread_t *tid, const pthread_attr_t *attr,
				     void *(*entry)(void *), void *arg)
{
	if (fail_create && workers.size() == 1)
		return EAGAIN;
	return __real_pthread_create(tid, attr, entry, arg);
}
extern "C" int __wrap_pthread_detach(pthread_t tid)
{
	workers.push_back(tid);
	return 0;
}

extern "C" long bpftime_syscall_server__dispatch_raw_syscall(
	long, long, long, long, long, long, long, long, long, long)
{
	return -ENOSYS;
}

extern "C" long bpftime_perf_event_raw(long nr, long a, long b, long c,
				       long d, long e, long f)
{
	if (nr == SYS_prctl)
		return allow_install ? 0 : -EACCES;
	if (nr == SYS_seccomp) {
		if (a != SECCOMP_SET_MODE_FILTER || !c)
			return -EINVAL;
		auto *p = reinterpret_cast<sock_fprog *>(c);
		captured_filter.assign(p->filter, p->filter + p->len);
		return 42;
	}
	if (nr == SYS_ioctl && b == SECCOMP_IOCTL_NOTIF_RECV) {
		static thread_local int receives;
		auto *request = reinterpret_cast<seccomp_notif *>(c);
		if (tracefs) {
			if (receives == std::size(modes))
				return -EBADF;
			request->id = receives;
			request->pid = syscall(SYS_gettid);
			request->data.nr = SYS_openat;
			request->data.args[0] = AT_FDCWD;
			request->data.args[1] = reinterpret_cast<uint64_t>(event_path);
			request->data.args[2] = modes[receives++];
			return 0;
		}
		if (receives++)
			return -EBADF;
		request->id = 123;
		request->pid = 0; // Not a thread in the owner process.
		request->data.nr = SYS_openat;
		request->data.args[1] = 1; // Must never dereference child data.
		return 0;
	}
	if (nr == SYS_ioctl && b == SECCOMP_IOCTL_NOTIF_SEND) {
		auto *response = reinterpret_cast<seccomp_notif_resp *>(c);
		if (tracefs) {
			if (!response->error) {
				if (!response->id)
					++redirected;
				close(response->val);
			} else if (response->id && response->error == -ENOSYS) {
				++native;
			}
			return 0;
		}
		if (response->id == 123 &&
		    response->flags == SECCOMP_USER_NOTIF_FLAG_CONTINUE)
			++continued;
		return 0;
	}
	if (nr == SYS_openat && tracefs &&
	    !strcmp(reinterpret_cast<const char *>(b), event_path))
		return -ENOENT;
	if (nr == SYS_openat && fail_write && (c & O_CREAT))
		c = O_RDONLY | O_CLOEXEC;
	const auto rc = syscall(nr, a, b, c, d, e, f);
	return rc < 0 ? -errno : rc;
}

TEST_CASE("Failed owner check resumes the intercepted host syscall")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	allow_install = true;
	const bool installed = install();
	allow_install = false;
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE(installed);
	REQUIRE(continued == 4);
}

TEST_CASE("Failed seccomp installation cancels waiting workers")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	const bool installed = install();
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE_FALSE(installed);
	REQUIRE(bpftime_seccomp_listener == -2);
}

TEST_CASE("Worker construction failure cancels partially started seccomp setup")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	fail_create = allow_install = true;
	const bool installed = install();
	fail_create = allow_install = false;
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE_FALSE(installed);
	REQUIRE(bpftime_seccomp_listener == -2);
}

TEST_CASE("Post-install logging failure preserves the live seccomp listener")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	auto previous = spdlog::default_logger();
	char path[] = "/tmp/bpftime-seccomp-log-XXXXXX";
	int fd = mkstemp(path);
	REQUIRE(fd >= 0);
	close(fd);
	fail_write = true;
	bpftime::log_output::setup(path);
	fail_write = false;
	REQUIRE(bpftime::log_output::bpftime_log_enabled.load());
	allow_install = true;
	const bool installed = install();
	allow_install = false;
	bpftime::log_output::bpftime_log_drain(true);
	unlink(path);
	CHECK_FALSE(bpftime::log_output::bpftime_log_enabled.load());
	spdlog::set_default_logger(previous);
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE(installed);
	REQUIRE(bpftime_seccomp_listener == 42);
}

TEST_CASE("Foreign-ABI syscalls fail open instead of killing the process")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	captured_filter.clear();
	allow_install = true;
	const bool installed = install();
	allow_install = false;
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE(installed);
	REQUIRE(captured_filter.size() >= 4);

	// The program loads seccomp_data.arch and skips the mismatch rule only
	// when the process's native ABI matches.
	REQUIRE(captured_filter[0].code == (BPF_LD | BPF_W | BPF_ABS));
	REQUIRE(captured_filter[1].code == (BPF_JMP | BPF_JEQ | BPF_K));
	REQUIRE(captured_filter[1].k == native_arch);
	REQUIRE(captured_filter[1].jt == 1);

	// Regression: a foreign-ABI syscall (e.g. a 32-bit compat syscall) must
	// be handed to the kernel instead of terminating the process with SIGSYS.
	REQUIRE(captured_filter[2].code == (BPF_RET | BPF_K));
	REQUIRE(captured_filter[2].k == SECCOMP_RET_ALLOW);

	// The trailing default rule still allows every unlisted native syscall.
	REQUIRE(captured_filter.back().code == (BPF_RET | BPF_K));
	REQUIRE(captured_filter.back().k == SECCOMP_RET_ALLOW);

	// No installed rule may kill the process.
	for (const struct sock_filter &insn : captured_filter)
		REQUIRE(insn.k != SECCOMP_RET_KILL_PROCESS);
}


TEST_CASE("Raw openat redirection preserves tracefs write intent",
	  "[tracefs-write-intent]")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	tracefs = allow_install = true;
	const bool installed = install();
	tracefs = allow_install = false;
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE(installed);
	// Each of the four workers reads the materialized file once. All
	// write-capable modes must reach the ordinary dispatch entry.
	CHECK(redirected == 4);
	CHECK(native == 4 * (std::size(modes) - 1));
}
