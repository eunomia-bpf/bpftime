// Rootless seccomp USER_NOTIF failure-path tests, ported from the deleted
// attach/seccomp_attach_impl/test/test_seccomp_failure.cpp after the notifier
// moved into the self-contained runtime/syscall-server.
//
// The notifier is compiled without C++ exceptions (-fno-exceptions), so failure
// paths are tested through real POSIX syscall / pthread_create errors:
// failed/partial filter install or worker creation publishes listener state -2,
// foreign-ABI syscalls fail open, and tracefs openat preserves write intent.

#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <pthread.h>
#include <string>
#include <vector>

#include "../seccomp_notifier.cpp"

namespace {
std::atomic<bool> allow_install{ false };
std::atomic<int> pthread_create_failures_after{ -1 };

// Copy of the classic-BPF program handed to the seccomp() syscall, captured
// in __wrap_syscall so test cases can assert on the installed filter itself.
std::vector<sock_filter> captured_filter;
bool filter_captured = false;
} // namespace

long
dispatch_syscall(long, long, long, long, long, long, long) noexcept
{
	return -ENOSYS;
}

namespace bpftime {
namespace seccomp {
int64_t
raw_syscall(int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
	    int64_t)
{
	return -ENOSYS;
}
} // namespace seccomp
// Standalone seam: the notifier is compiled without syscall_server_utils.cpp
// in this harness. Failure paths do not redirect; the dedicated tracefs
// path below exercises write-intent forwarding through the seam.
std::optional<std::string>
resolve_redirected_path(const std::filesystem::path &path, bool writable)
{
	if (path == "/sys/kernel/tracing/kprobe_events" && !writable)
		return std::string("/dev/null");
	return std::nullopt;
}
} // namespace bpftime

extern "C" int __real_pthread_create(pthread_t *, const pthread_attr_t *,
				     void *(*)(void *), void *);

extern "C" int
__wrap_pthread_create(pthread_t *thread, const pthread_attr_t *attr,
		      void *(*start_routine)(void *), void *arg)
{
	if (pthread_create_failures_after.load() >= 0 &&
	    pthread_create_failures_after.fetch_sub(1) == 0) {
		pthread_create_failures_after = -1;
		return EAGAIN;
	}
	return __real_pthread_create(thread, attr, start_routine, arg);
}

extern "C" int
__wrap_ioctl(int, unsigned long, ...)
{
	errno = EBADF;
	return -1;
}

extern "C" int
__wrap_prctl(int, ...)
{
	if (allow_install.load())
		return 0;
	errno = EACCES;
	return -1;
}

TEST_CASE("Failed seccomp installation cancels waiting workers")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	bpftime::seccomp::go_seccomp_listener.store(-1);
	const bool installed = bpftime::seccomp::install_seccomp_tracer();
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE_FALSE(installed);
	REQUIRE(bpftime::seccomp::go_seccomp_listener.load() == -2);
}

TEST_CASE("Worker construction failure cancels partially started seccomp setup")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	bpftime::seccomp::go_seccomp_listener.store(-1);
	pthread_create_failures_after = 1;
	const bool installed = bpftime::seccomp::install_seccomp_tracer();
	pthread_create_failures_after = -1;
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE_FALSE(installed);
	REQUIRE(bpftime::seccomp::go_seccomp_listener.load() == -2);
}

extern "C" long
__wrap_syscall(long number, ...)
{
	va_list args;
	va_start(args, number);
	int operation = va_arg(args, int);
	(void)va_arg(args, unsigned long); // seccomp flags
	void *filter_arg = va_arg(args, void *);
	va_end(args);
	if (allow_install.load() && number == SYS_seccomp) {
		if (operation == SECCOMP_SET_MODE_FILTER &&
		    filter_arg != nullptr) {
			const auto *program =
				static_cast<const sock_fprog *>(filter_arg);
			captured_filter.assign(
				program->filter,
				program->filter + program->len);
			filter_captured = true;
		}
		return 42;
	}
	errno = ENOSYS;
	return -1;
}

TEST_CASE("Foreign-ABI syscalls fail open instead of killing the process")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	bpftime::seccomp::go_seccomp_listener.store(-1);
	captured_filter.clear();
	filter_captured = false;
	allow_install = true;
	const bool installed = bpftime::seccomp::install_seccomp_tracer();
	allow_install = false;
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE(installed);
	REQUIRE(filter_captured);
	REQUIRE(captured_filter.size() >= 4);

	// The program loads seccomp_data.arch and skips the mismatch rule only
	// when the process's native ABI matches.
	REQUIRE(captured_filter[0].code == (BPF_LD | BPF_W | BPF_ABS));
	REQUIRE(captured_filter[1].code == (BPF_JMP | BPF_JEQ | BPF_K));
	REQUIRE(captured_filter[1].k == BPFTIME_SECCOMP_AUDIT_ARCH);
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
	const char *path = "/sys/kernel/tracing/kprobe_events";
	int64_t args[7] = { __NR_openat, AT_FDCWD,
			    reinterpret_cast<int64_t>(path), O_RDONLY };
	auto read = bpftime::seccomp::dispatch_redirected_path_syscall(args);
	REQUIRE(read.has_value());
	CHECK(*read == -ENOSYS); // The harness raw-syscall seam ran.
	for (int flags : { O_WRONLY, O_RDWR, O_RDONLY | O_TRUNC,
			   O_RDONLY | O_CREAT }) {
		args[3] = flags;
		CHECK_FALSE(bpftime::seccomp::dispatch_redirected_path_syscall(args)
			    .has_value());
	}
}
