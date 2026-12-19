/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits.h>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/wait.h>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#include <ucontext.h>
#endif

extern "C" uint64_t bpftime_get_current_comm(uint64_t buf, uint64_t size,
					     uint64_t, uint64_t, uint64_t);
extern "C" void bpftime_copy_comm(char *buf, size_t size, const char *comm);

static std::string current_exe_basename()
{
	char path[PATH_MAX];
	auto len = readlink("/proc/self/exe", path, sizeof(path) - 1);
	REQUIRE(len > 0);
	path[len] = 0;
	std::string full(path);
	return full.substr(full.find_last_of('/') + 1);
}

TEST_CASE("bpf_get_current_comm returns the basename and always NUL-terminates",
	  "[helpers][comm]")
{
	const auto expected = current_exe_basename();
	char comm[256];
	std::memset(comm, 0x5a, sizeof(comm));
	REQUIRE(bpftime_get_current_comm(reinterpret_cast<uint64_t>(comm),
					 sizeof(comm), 0, 0, 0) == 0);
	REQUIRE(std::strlen(comm) < sizeof(comm));
	REQUIRE(std::string(comm) == expected);
	char again[256]; // Repeated calls stay consistent when served from the
			 // BSS cache.
	REQUIRE(bpftime_get_current_comm(reinterpret_cast<uint64_t>(again),
					 sizeof(again), 0, 0, 0) == 0);
	REQUIRE(std::string(again) == expected);
	char small[8];
	std::memset(small, 0x5a, sizeof(small));
	REQUIRE(bpftime_get_current_comm(reinterpret_cast<uint64_t>(small),
					 sizeof(small), 0, 0, 0) == 0);
	REQUIRE(small[sizeof(small) - 1] == '\0'); // Kernel semantics: truncate
						   // to size-1, force NUL.
	const size_t prefix = std::min(sizeof(small) - 1, expected.size());
	REQUIRE(std::memcmp(small, expected.data(), prefix) == 0);
	REQUIRE(std::strlen(small) == prefix);
}

TEST_CASE("bpftime_copy_comm matches kernel comm-copy semantics",
	  "[helpers][comm]")
{
	char buf[16];
	std::memset(buf, 0x5a, sizeof(buf));
	bpftime_copy_comm(buf, sizeof(buf), "short");
	REQUIRE(std::string(buf) == "short");
	REQUIRE(buf[5] == '\0');
	REQUIRE(buf[6] == '\0'); // strncpy zero-pads the remaining tail.
	const char long_name[] =
		"bpftime-runtime-comm-reentry-probe-0123456789abcdef";
	char small[8];
	std::memset(small, 0x5a, sizeof(small));
	bpftime_copy_comm(small, sizeof(small), long_name);
	REQUIRE(std::memcmp(small, long_name, sizeof(small) - 1) == 0);
	REQUIRE(small[sizeof(small) - 1] == '\0');
	REQUIRE(std::strlen(small) == sizeof(small) - 1);
	char one[1] = { static_cast<char>(0x5a) };
	bpftime_copy_comm(one, sizeof(one), "name");
	REQUIRE(one[0] == '\0'); // size == 1: only the terminator fits.
	char zero[4], sentinel[4];
	std::memset(zero, 0x5a, sizeof(zero));
	std::memset(sentinel, 0x5a, sizeof(sentinel));
	bpftime_copy_comm(zero, 0, "name");
	REQUIRE(std::memcmp(zero, sentinel, sizeof(zero)) == 0); // size == 0:
								 // destination
								 // untouched.
}

#if defined(__linux__)
// The cases below probe bpftime-only LD_PRELOAD properties that the kernel
// selftests gate cannot observe: zero libc heap allocation on the first call,
// a BSS comm cache published through pthread_once that is safe under threads
// and resets across fork/execve, and operation on a guarded 4 KiB stack.
namespace
{
// Longer than the common libstdc++ std::string small-string capacity (15
// bytes), so the old cached std::string implementation had to heap-allocate.
constexpr const char *long_executable_name =
	"bpftime-runtime-comm-reentry-probe-0123456789abcdef";
constexpr const char *reentry_env = "BPFTIME_TEST_COMM_REENTRY";
thread_local bool comm_alloc_tracking = false;
thread_local unsigned comm_alloc_count = 0;
} // namespace

// The runtime test binary links -Wl,--wrap=malloc/calloc/realloc globally.
// While tracking is open every allocator entry is counted, proving the helper
// performs no heap allocation; glibc-internal __libc_malloc aliases are
// outside the wrap's reach.
extern "C" {
void *__real_malloc(size_t) noexcept;
void *__real_calloc(size_t, size_t) noexcept;
void *__real_realloc(void *, size_t) noexcept;
extern char **environ;

void *__wrap_malloc(size_t n) noexcept
{
	if (comm_alloc_tracking)
		++comm_alloc_count;
	return __real_malloc(n);
}
void *__wrap_calloc(size_t a, size_t b) noexcept
{
	if (comm_alloc_tracking)
		++comm_alloc_count;
	return __real_calloc(a, b);
}
void *__wrap_realloc(void *p, size_t n) noexcept
{
	if (comm_alloc_tracking)
		++comm_alloc_count;
	return __real_realloc(p, n);
}
}

static int run_comm_reentry_self_check()
{
	char comm[256];
	comm_alloc_count = 0;
	comm_alloc_tracking = true;
	auto rc = bpftime_get_current_comm(reinterpret_cast<uint64_t>(comm),
					   sizeof(comm), 0, 0, 0);
	comm_alloc_tracking = false;
	if (rc != 0)
		return 3;
	if (comm_alloc_count != 0) // 2: the helper entered the allocator.
		return 2;
	if (std::string(comm) != long_executable_name)
		return 4;
	return 0;
}

// Executable with long_executable_name as its basename in a temporary
// directory. /proc/self/exe resolves symlinks, so a hard link is used (with a
// real copy fallback across filesystems) instead of a symlink.
struct long_named_executable {
	std::string dir, path;

	~long_named_executable()
	{
		if (!path.empty())
			::unlink(path.c_str());
		if (!dir.empty())
			::rmdir(dir.c_str());
	}
};

static long_named_executable make_long_named_executable()
{
	long_named_executable fixture;
	char self[PATH_MAX];
	auto len = readlink("/proc/self/exe", self, sizeof(self) - 1);
	REQUIRE(len > 0);
	self[len] = 0;
	char dir_template[] = "/tmp/bpftime-comm-XXXXXX";
	char *dir = mkdtemp(dir_template);
	REQUIRE(dir != nullptr);
	fixture.dir = dir;
	fixture.path = std::string(dir) + "/" + long_executable_name;
	if (::link(self, fixture.path.c_str()) != 0) {
		REQUIRE((errno == EXDEV || errno == EPERM));
		std::ifstream in(self, std::ios::binary);
		std::ofstream out(fixture.path,
				   std::ios::binary | std::ios::trunc);
		REQUIRE(in.is_open());
		REQUIRE(out.is_open());
		out << in.rdbuf();
		out.close();
		REQUIRE(static_cast<bool>(out));
		REQUIRE(::chmod(fixture.path.c_str(), 0755) == 0);
	}
	return fixture;
}

static void exec_self_named(const long_named_executable &fixture)
{
	setenv(reentry_env, "1", 1);
	// Run only this case in the child: without a test spec it would run
	// the whole suite first and fail on any host-unsupported case.
	char test_name[] =
		"bpf_get_current_comm makes no heap allocation on first call";
	char *const argv[] = { const_cast<char *>(fixture.path.c_str()),
			       test_name, nullptr };
	execve(fixture.path.c_str(), argv, environ);
	_exit(5);
}

TEST_CASE("bpf_get_current_comm makes no heap allocation on first call",
	  "[helpers][comm][reentry]")
{
	if (getenv(reentry_env) != nullptr)
		std::exit(run_comm_reentry_self_check());
	auto fixture = make_long_named_executable();
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0)
		exec_self_named(fixture);
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	// 2 = helper allocated; 3/4/5 = fixture or behavior failure.
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("bpf_get_current_comm publishes one stable name under concurrency",
	  "[helpers][comm]")
{
	const auto expected = current_exe_basename();
	constexpr unsigned thread_count = 8, calls_per_thread = 200;
	// Release every worker together so the once-only first publication is
	// contended instead of serialized by thread creation.
	std::atomic<unsigned> ready{ 0 }, completed{ 0 }, failures{ 0 };
	std::atomic<bool> start{ false };
	std::vector<std::thread> workers;
	workers.reserve(thread_count);
	for (unsigned t = 0; t < thread_count; ++t) {
		workers.emplace_back([&] {
			ready.fetch_add(1, std::memory_order_acq_rel);
			while (!start.load(std::memory_order_acquire)) {
			}
			for (unsigned i = 0; i < calls_per_thread; ++i) {
				char comm[256];
				if (bpftime_get_current_comm(
					    reinterpret_cast<uint64_t>(comm),
					    sizeof(comm), 0, 0, 0) != 0 ||
				    std::string(comm) != expected)
					failures.fetch_add(
						1, std::memory_order_acq_rel);
			}
			completed.fetch_add(1, std::memory_order_acq_rel);
		});
	}
	while (ready.load(std::memory_order_acquire) != thread_count) {
	}
	start.store(true, std::memory_order_release);
	for (auto &worker : workers)
		worker.join();
	// Assert on the main thread: Catch2 tracking inside worker threads is
	// best-effort and would make the reported count nondeterministic.
	REQUIRE(completed.load(std::memory_order_acquire) == thread_count);
	REQUIRE(failures.load(std::memory_order_acquire) == 0);
}

TEST_CASE("bpf_get_current_comm survives fork and refreshes after execve",
	  "[helpers][comm][reentry]")
{
	// Fill the cache in the parent so the child forks with a populated BSS
	// cache and the atfork child handler runs against it.
	char parent_comm[256];
	REQUIRE(bpftime_get_current_comm(
			reinterpret_cast<uint64_t>(parent_comm),
			sizeof(parent_comm), 0, 0, 0) == 0);
	const std::string parent_name(parent_comm);
	auto fixture = make_long_named_executable();
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		// /proc/self/exe is unchanged by fork: whether the child uses
		// the inherited entry or re-resolves after the atfork reset,
		// the reported name must stay the parent's basename.
		char child_comm[256];
		if (bpftime_get_current_comm(
			    reinterpret_cast<uint64_t>(child_comm),
			    sizeof(child_comm), 0, 0, 0) != 0 ||
		    std::string(child_comm) != parent_name)
			_exit(6);
		// execve rebuilds the address space and BSS cache, so the
		// long-named image observes its own basename.
		exec_self_named(fixture);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	// 5 = execve failed; 6 = fork inheritance broke; other non-zero codes
	// come from the reentry self-check in the execve'd image.
	REQUIRE(WEXITSTATUS(status) == 0);
}

static int comm_small_stack_result;
static void call_comm_on_small_stack()
{
	char comm[16];
	comm_small_stack_result =
		bpftime_get_current_comm((uintptr_t)comm, sizeof(comm), 0, 0,
					 0) ||
		bpftime_get_current_comm((uintptr_t)comm, sizeof(comm), 0, 0,
					 0);
}

TEST_CASE("comm cold and cached calls fit a guarded small stack",
	  "[helpers][comm][comm-small-stack]")
{
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		rlimit cores{ 0, 0 };
		setrlimit(RLIMIT_CORE, &cores);
		const size_t page = sysconf(_SC_PAGESIZE);
		void *area = mmap(nullptr, 3 * page, PROT_NONE,
				  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (area == MAP_FAILED ||
		    mprotect((char *)area + page, page,
			     PROT_READ | PROT_WRITE))
			_exit(77);
		ucontext_t caller{}, small{};
		if (getcontext(&small))
			_exit(77);
		small.uc_stack.ss_sp = (char *)area + page;
		// Keep the stack budget fixed on hosts with larger pages.
		small.uc_stack.ss_size = 4096;
		small.uc_link = &caller;
		makecontext(&small, call_comm_on_small_stack, 0);
		if (swapcontext(&caller, &small))
			_exit(77);
		_exit(comm_small_stack_result);
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	if (WIFEXITED(status) && WEXITSTATUS(status) == 77)
		SKIP("guarded ucontext stack unavailable");
	REQUIRE(WIFEXITED(status));
	CHECK(WEXITSTATUS(status) == 0);
}
#endif
