// Rootless seccomp USER_NOTIF failure-path tests, ported from the deleted
// attach/seccomp_attach_impl/test/test_seccomp_failure.cpp after the notifier
// moved into the self-contained syscall-server.
//
// Adaptation: the cross-component get_call_hook() seam was removed and the
// object-local dispatch_syscall() is noexcept, so a dispatch failure now
// reaches the worker catch(...) through a throwing allocation in the
// non-noexcept mapped-file resolver instead of a throwing hook function.
// The safety contract under test is unchanged: a failed notification is
// answered with SECCOMP_USER_NOTIF_FLAG_CONTINUE so the host thread is never
// abandoned, and failed/partial filter install publishes listener state -2.

#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <condition_variable>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <new>
#include <string>
#include <vector>

#include "../seccomp_notifier.cpp"
#include "log_output.hpp"

namespace {
std::mutex response_mutex;
std::condition_variable response_ready;
uint32_t response_flags = 0;
uint64_t response_id = 0;
std::atomic<bool> allow_install{ false };
// Armed on the worker thread inside its RECV wrapper.
thread_local bool fail_worker_next_alloc = false;
std::atomic<int> worker_allocations_before_failure{ -1 };

// Long enough to defeat std::string SSO, forcing a heap allocation in
// rootless::resolve_map_files_path() when building the /proc/<pid>/maps path.
const char *mapped_openat_path = "/proc/999999/map_files/7f0000-7f1000";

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

extern "C" long __real_syscall(long, ...);

namespace bpftime {
int64_t
raw_syscall(int64_t nr, int64_t a, int64_t b, int64_t c, int64_t d,
	    int64_t, int64_t) noexcept
{
	// Give the logger a real read-only file so its first write fails.
	if (nr == SYS_openat && (c & O_CREAT))
		c = O_RDONLY | O_CLOEXEC;
	else if (nr != SYS_flock && nr != SYS_fstat && nr != SYS_newfstatat &&
		 nr != SYS_write && nr != SYS_close)
		return -ENOSYS;
	const auto rc = __real_syscall(nr, a, b, c, d);
	return rc < 0 ? -errno : rc;
}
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

static bool
alloc_should_throw()
{
	if (fail_worker_next_alloc)
		return true;
	if (worker_allocations_before_failure.load() >= 0 &&
	    worker_allocations_before_failure.fetch_sub(1) == 0) {
		worker_allocations_before_failure = -1;
		return true;
	}
	return false;
}

void *
operator new(size_t size)
{
	if (alloc_should_throw())
		throw std::bad_alloc();
	if (void *memory = std::malloc(size ? size : 1))
		return memory;
	throw std::bad_alloc();
}
void *
operator new[](size_t size)
{
	if (alloc_should_throw())
		throw std::bad_alloc();
	if (void *memory = std::malloc(size ? size : 1))
		return memory;
	throw std::bad_alloc();
}
void
operator delete(void *memory) noexcept
{
	std::free(memory);
}
void
operator delete(void *memory, size_t) noexcept
{
	std::free(memory);
}
void
operator delete[](void *memory) noexcept
{
	std::free(memory);
}

extern "C" int
__wrap_ioctl(int, unsigned long operation, ...)
{
	va_list args;
	va_start(args, operation);
	void *data = va_arg(args, void *);
	va_end(args);
	if (operation == SECCOMP_IOCTL_NOTIF_RECV) {
		static thread_local int receives = 0;
		if (receives++ == 0) {
			auto *request = static_cast<seccomp_notif *>(data);
			request->id = 123;
			request->data.nr = __NR_openat;
			request->data.args[1] =
				reinterpret_cast<uint64_t>(mapped_openat_path);
			fail_worker_next_alloc = true;
			return 0;
		}
		errno = EBADF;
		return -1;
	}
	auto *response = static_cast<seccomp_notif_resp *>(data);
	std::lock_guard lock(response_mutex);
	response_flags = response->flags;
	response_id = response->id;
	fail_worker_next_alloc = false;
	response_ready.notify_one();
	return 0;
}

TEST_CASE("Seccomp emulation failure resumes the intercepted host syscall")
{
	// Self-check: the global replacement must actually intercept allocations.
	fail_worker_next_alloc = true;
	bool self_threw = false;
	try {
		auto *volatile p = new int;
		(void)p;
	} catch (const std::bad_alloc &) {
		self_threw = true;
	}
	fail_worker_next_alloc = false;
	REQUIRE(self_threw);

	bpftime::seccomp::go_seccomp_listener.store(42);
	bpftime::seccomp::start_go_seccomp_workers();
	std::unique_lock lock(response_mutex);
	REQUIRE(response_ready.wait_for(lock, std::chrono::seconds(3), [] {
		return response_flags == SECCOMP_USER_NOTIF_FLAG_CONTINUE &&
		       response_id == 123;
	}));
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
	worker_allocations_before_failure = 1;
	const bool installed = bpftime::seccomp::install_seccomp_tracer();
	worker_allocations_before_failure = -1;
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

TEST_CASE("Post-install logging failure preserves the live seccomp listener")
{
	REQUIRE(setenv("BPFTIME_GO_SECCOMP", "1", 1) == 0);
	auto previous_logger = spdlog::default_logger();
	// A read-only regular file passes the inode checks but fails the write.
	char path[] = "/tmp/bpftime-seccomp-log-XXXXXX";
	int fd = mkstemp(path);
	REQUIRE(fd >= 0);
	close(fd);
	bpftime::log_output::setup(path);
	REQUIRE(bpftime::log_output::enabled.load());
	bpftime::seccomp::go_seccomp_listener.store(-1);
	allow_install = true;
	const bool installed = bpftime::seccomp::install_seccomp_tracer();
	allow_install = false;
	bpftime::log_output::drain(true);
	unlink(path);
	CHECK_FALSE(bpftime::log_output::enabled.load());
	spdlog::set_default_logger(previous_logger);
	unsetenv("BPFTIME_GO_SECCOMP");
	REQUIRE(installed);
	REQUIRE(bpftime::seccomp::go_seccomp_listener.load() == 42);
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
