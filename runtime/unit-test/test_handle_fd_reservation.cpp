/* SPDX-License-Identifier: MIT
 *
 * Regression tests for mocked BPF handle fd reservation.
 *
 * BPF_BTF_LOAD, BPF_MAP_CREATE, BPF_PROG_LOAD and BPF_LINK_CREATE only
 * need a unique kernel fd number as a handle slot. The syscall server
 * reserves that slot with a real /dev/null descriptor which:
 *   - carries FD_CLOEXEC so handles never leak across execve,
 *   - returns an fd >= 3 even when a standard descriptor is closed,
 *   - never leaves a /tmp/bpftime-mock.* dentry behind.
 * Standalone libruntime calls (fd == -1) only reserve a shared-memory
 * slot and never open an OS descriptor.
 * BPF_RAW_TRACEPOINT_OPEN keeps a regular-file backing on purpose; see the
 * fstat() contract in test_system_analysis_ptregs.cpp.
 */
#include "catch2/catch_test_macros.hpp"
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "syscall_context.hpp"
#include "local_epoll.hpp"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <linux/bpf.h>
#include <string>
#include <sys/syscall.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

namespace
{
struct reservation_shm_fixture {
	std::string shm_name;
	bool initialized = false;

	reservation_shm_fixture()
	{
		// Honor an externally provided shm name (parallel test
		// lanes isolate themselves this way); otherwise derive a
		// process-unique one.
		const char *existing = getenv("BPFTIME_GLOBAL_SHM_NAME");
		shm_name = existing != nullptr ?
			std::string(existing) :
			("bpftime_test_r3_" + std::to_string(getpid()));
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(),
				1) == 0);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		initialized = true;
	}

	~reservation_shm_fixture()
	{
		if (initialized) {
			bpftime_destroy_global_shm();
			bpftime_remove_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
	}
};

std::vector<std::string>
snapshot_mock_tmp_entries()
{
	std::vector<std::string> entries;
	std::error_code ec;
	for (const auto &path :
	     std::filesystem::directory_iterator("/tmp", ec)) {
		const std::string name = path.path().filename().string();
		if (name.rfind("bpftime-mock.", 0) == 0)
			entries.push_back(name);
	}
	return entries;
}

bool fd_is_cloexec(int fd)
{
	int flags = fcntl(fd, F_GETFD);
	return flags >= 0 && (flags & FD_CLOEXEC) != 0;
}

std::string fd_backing_path(int fd)
{
	const std::string link =
		"/proc/self/fd/" + std::to_string(fd);
	char buf[128] = {};
	ssize_t n = readlink(link.c_str(), buf, sizeof(buf) - 1);
	if (n < 0)
		return {};
	return std::string(buf, static_cast<size_t>(n));
}

// True while any open descriptor of this process still points at a
// bpftime-mock temp file (including unlinked ones, which readlink
// reports with a " (deleted)" suffix). Unlike a /tmp dentry snapshot
// this is race-free against foreign processes and fails on the old
// mkostemp-based reservation while the handle is open.
bool any_open_mock_tmp_fd()
{
	std::error_code ec;
	for (const auto &entry :
	     std::filesystem::directory_iterator("/proc/self/fd", ec)) {
		char buf[128] = {};
	ssize_t n = readlink(entry.path().c_str(), buf,
				     sizeof(buf) - 1);
		if (n > 0 &&
		    std::string(buf, static_cast<size_t>(n))
			    .find("bpftime-mock.") !=
			    std::string::npos)
			return true;
	}
	return false;
}

void require_reserved_handle(int fd)
{
	REQUIRE(fd >= 3);
	REQUIRE(fd_is_cloexec(fd));
	REQUIRE(fd_backing_path(fd) == "/dev/null");
	REQUIRE_FALSE(any_open_mock_tmp_fd());
}

// Number of OS descriptors currently open in this process.
std::size_t count_open_fds()
{
	std::error_code ec;
	std::size_t count = 0;
	for (auto it = std::filesystem::directory_iterator("/proc/self/fd", ec);
	     !ec && it != std::filesystem::directory_iterator(); ++it)
		++count;
	return count;
}

// A standalone shm slot is only a shared-memory index; handle ids stay
// above the standard descriptors. Whether the same number names an
// unrelated OS fd is irrelevant, so the no-leak contract is checked via
// count_open_fds() at the call sites.
void require_pure_shm_slot(int fd)
{
	REQUIRE(fd >= 3);
}
} // namespace

TEST_CASE("mocked bpf handles reserve cloexec /dev/null fds without temp files",
	  "[syscall-server][handle-fd]")
{
	reservation_shm_fixture fixture;
	syscall_context ctx;

	const auto before = snapshot_mock_tmp_entries();

	SECTION("BPF_BTF_LOAD")
	{
		union bpf_attr attr {};
		int fd = (int)ctx.handle_sysbpf(BPF_BTF_LOAD, &attr,
						 sizeof(attr));
		require_reserved_handle(fd);
		REQUIRE(ctx.handle_close(fd) == 0);
	}

	SECTION("BPF_MAP_CREATE reserves a real descriptor")
	{
		union bpf_attr attr {};
		attr.map_type = BPF_MAP_TYPE_ARRAY;
		attr.key_size = sizeof(uint32_t);
		attr.value_size = sizeof(uint64_t);
		attr.max_entries = 1;
		int map_fd = (int)ctx.handle_sysbpf(BPF_MAP_CREATE, &attr,
						     sizeof(attr));
		require_reserved_handle(map_fd);
		struct bpf_map_info info {};
		union bpf_attr query {};
		query.info.bpf_fd = map_fd;
		query.info.info = (uintptr_t)&info;
		query.info.info_len = sizeof(info);
		REQUIRE(ctx.handle_sysbpf(BPF_OBJ_GET_INFO_BY_FD, &query,
					 sizeof(query)) == 0);
		REQUIRE(info.btf_id == 0);

		REQUIRE(ctx.handle_close(map_fd) == 0);
	}

	SECTION("standalone fd == -1 reserves pure shm slots without OS fds")
	{
		bpftime::bpf_map_attr shm_attr {
			.type = BPF_MAP_TYPE_ARRAY,
			.key_size = sizeof(uint32_t),
			.value_size = sizeof(uint64_t),
			.max_ents = 1
		};
		ebpf_inst insns[2] = {
			{ .code = (uint8_t)(BPF_ALU64 | BPF_MOV | BPF_K),
			  .dst_reg = BPF_REG_0,
			  .src_reg = 0,
			  .off = 0,
			  .imm = 0 },
			{ .code = (uint8_t)(BPF_JMP | BPF_EXIT),
			  .dst_reg = 0,
			  .src_reg = 0,
			  .off = 0,
			  .imm = 0 },
		};

		const std::size_t fds_before = count_open_fds();
		int map_fd = bpftime_maps_create(-1, "slot_map", shm_attr);
		require_pure_shm_slot(map_fd);
		int prog_fd = bpftime_progs_create(-1, insns, 2,
						   "slot_prog",
						   BPF_PROG_TYPE_KPROBE);
		require_pure_shm_slot(prog_fd);
		REQUIRE(prog_fd != map_fd);
		// Neither creation opened an OS descriptor.
		REQUIRE(count_open_fds() == fds_before);

		// Closing only clears the shared-memory slot; the OS fd
		// table stays untouched.
		bpftime_close(map_fd);
		bpftime_close(prog_fd);
		REQUIRE(count_open_fds() == fds_before);
	}

	SECTION("BPF_PROG_LOAD")
	{
		ebpf_inst insns[2] = {
			{ .code = (uint8_t)(BPF_ALU64 | BPF_MOV | BPF_K),
			  .dst_reg = BPF_REG_0,
			  .src_reg = 0,
			  .off = 0,
			  .imm = 0 },
			{ .code = (uint8_t)(BPF_JMP | BPF_EXIT),
			  .dst_reg = 0,
			  .src_reg = 0,
			  .off = 0,
			  .imm = 0 },
		};
		char license[] = "MIT";
		for (auto kind : { BPF_PROG_TYPE_KPROBE,
				   BPF_PROG_TYPE_PERF_EVENT,
				   BPF_PROG_TYPE_TRACEPOINT }) {
			union bpf_attr attr {};
			attr.prog_type = kind;
			attr.insn_cnt = 2;
			attr.insns = (uint64_t)(uintptr_t)insns;
			attr.license = (uint64_t)(uintptr_t)license;
			int prog_fd = (int)ctx.handle_sysbpf(
				BPF_PROG_LOAD, &attr, sizeof(attr));
			require_reserved_handle(prog_fd);
			const auto &program = std::get<bpftime::bpf_prog_handler>(
				bpftime::shm_holder.global_shared_memory.get_handler(prog_fd));
			REQUIRE(static_cast<uint32_t>(program.type) == attr.prog_type);
			REQUIRE(ctx.handle_close(prog_fd) == 0);
		}
	}

	SECTION("BPF_LINK_CREATE reservation happens before validation")
	{
		// The link itself cannot be created without valid prog and
		// target fds, but the handle reservation runs first, so the
		// call must still leave no temp-file dentry behind.
		union bpf_attr attr {};
		attr.link_create.prog_fd = (uint32_t)-1;
		attr.link_create.target_fd = (uint32_t)-1;
		attr.link_create.attach_type = BPF_PERF_EVENT;
		// Validation rejects the invalid fds, so the call fails and
		// the failure path releases the reserved fd without leaving
		// a bpftime-mock descriptor.
		REQUIRE(ctx.handle_sysbpf(BPF_LINK_CREATE, &attr,
					   sizeof(attr)) == -1);
	}

	// BPF_RAW_TRACEPOINT_OPEN is intentionally not covered here and not
	// converted to /dev/null: its emulated handle must back an unlinked
	// regular file so fstat() distinguishes it from a kernel anonymous
	// inode or a rejected syscall. That contract is asserted in
	// test_system_analysis_ptregs.cpp, which keeps using
	// create_unlinked_mock_fd() for this one path.

	const auto after = snapshot_mock_tmp_entries();
	for (const auto &name : after) {
		// No new bpftime-mock dentry may appear; entries created by
		// unrelated processes before this test ran are allowed.
		REQUIRE(std::find(before.begin(), before.end(), name) !=
			before.end());
	}
}

TEST_CASE("handle reservation moves low fds above fd 2",
	  "[syscall-server][handle-fd]")
{
	reservation_shm_fixture fixture;

	SECTION("integration: handles stay >= 3 with stdin closed")
	{
		pid_t pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			// Child: no Catch macros; report through exit status.
			// Framework startup may legitimately reuse a closed
			// std fd, so only assert the handle contract itself.
			close(STDIN_FILENO);
			syscall_context ctx;

			union bpf_attr attr {};
			int btf_fd = (int)ctx.handle_sysbpf(
				BPF_BTF_LOAD, &attr, sizeof(attr));
			bool btf_ok = btf_fd >= 3 && fd_is_cloexec(btf_fd) &&
				      fd_backing_path(btf_fd) ==
					      "/dev/null";
			if (btf_fd >= 0)
				(void)ctx.handle_close(btf_fd);

			bpftime::bpf_map_attr shm_attr {
				.type = BPF_MAP_TYPE_ARRAY,
				.key_size = sizeof(uint32_t),
				.value_size = sizeof(uint64_t),
				.max_ents = 1
			};
			int map_fd = bpftime_maps_create(
				-1, "r3_stdin_closed", shm_attr);
			// A standalone slot stays >= 3; it reserves no OS
			// descriptor regardless of which host fds are open.
			bool map_ok = map_fd >= 3;
			if (map_fd >= 0)
				bpftime_close(map_fd);

			_exit(btf_ok && map_ok ? 0 : 1);
		}

		int status = 0;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
	}

	SECTION("BPF_BTF_LOAD relocates a low fd above fd 2")
	{
		// Construct the context first so its startup fds cannot
		// interfere, then close stdin/stdout so the raw openat()
		// inside the handle reservation must return a descriptor
		// <= 2. The public bpf path relocates it above fd 2
		// atomically and releases the low descriptor. Keep stderr
		// for diagnostics.
		pid_t pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			syscall_context ctx;
			close(STDIN_FILENO);
			close(STDOUT_FILENO);

			union bpf_attr attr {};
			int fd = (int)ctx.handle_sysbpf(BPF_BTF_LOAD, &attr,
						       sizeof(attr));
			bool ok = fd >= 3 && fd_is_cloexec(fd) &&
				  fd_backing_path(fd) == "/dev/null" &&
				  fcntl(STDIN_FILENO, F_GETFD) == -1 &&
				  fcntl(STDOUT_FILENO, F_GETFD) == -1;
			if (fd >= 0)
				(void)ctx.handle_close(fd);

			_exit(ok ? 0 : 1);
		}

		int status = 0;
		REQUIRE(waitpid(pid, &status, 0) == pid);
		REQUIRE(WIFEXITED(status));
		REQUIRE(WEXITSTATUS(status) == 0);
	}
}
TEST_CASE("Array-of-maps rejects flags before resolving an inner descriptor",
	  "[syscall-server][map_in_map_flags]")
{
	reservation_shm_fixture fixture;
	syscall_context ctx;
	union bpf_attr a{};
	a.map_type = BPF_MAP_TYPE_ARRAY;
	a.key_size = a.value_size = sizeof(uint32_t);
	a.max_entries = 1;
	int inner = ctx.handle_sysbpf(BPF_MAP_CREATE, &a, sizeof(a));
	REQUIRE(inner >= 0);
	a.map_type = BPF_MAP_TYPE_ARRAY_OF_MAPS;
	a.inner_map_fd = inner;
	int outer = ctx.handle_sysbpf(BPF_MAP_CREATE, &a, sizeof(a));
	REQUIRE(outer >= 0);
	uint32_t key = 0;
	int invalid_inner = -1;
	a = {};
	a.map_fd = outer;
	a.key = reinterpret_cast<uintptr_t>(&key);
	a.value = reinterpret_cast<uintptr_t>(&invalid_inner);
	for (uint64_t flags : { 1ULL, 2ULL, 4ULL, 1ULL << 32 }) {
		a.flags = flags;
		CHECK(ctx.handle_sysbpf(BPF_MAP_UPDATE_ELEM, &a, sizeof(a)) == -1);
		CHECK(errno == EINVAL);
	}
	ctx.handle_close(outer);
	ctx.handle_close(inner);
}
// Run in a fresh process (startup runs once per process): a shm name longer
// than NAME_MAX makes start_up() fail, and the handler call that ran it must
// fall back to the original call instead of continuing on the mocked path.
TEST_CASE("Startup failure child", "[.][startup_failure_child]")
{
	if (getenv("BPFTIME_TEST_STARTUP_FAILURE_CHILD") == nullptr)
		return;
	syscall_context ctx;
	union bpf_attr a{};
	// key_size 0 is invalid for ARRAY, so the kernel answers EINVAL with
	// or without BPF privilege.
	a.map_type = BPF_MAP_TYPE_ARRAY;
	a.key_size = 0;
	a.value_size = sizeof(uint32_t);
	a.max_entries = 1;
	errno = 0;
	int kernel_fd = (int)syscall(__NR_bpf, BPF_MAP_CREATE, &a, sizeof(a));
	const int kernel_errno = errno;
	errno = 0;
	int fd = (int)ctx.handle_sysbpf(BPF_MAP_CREATE, &a, sizeof(a));
	// This first handler call runs the failing startup; it must still
	// reach the kernel and return the kernel's answer.
	const int handler_errno = errno;
	REQUIRE(kernel_fd == -1);
	CHECK(fd == -1);
	CHECK(handler_errno == kernel_errno);
	CHECK_FALSE(ctx.try_startup());
}

TEST_CASE("Handlers fall back to the original call when startup fails",
	  "[syscall-server][startup_failure]")
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setenv("BPFTIME_TEST_STARTUP_FAILURE_CHILD", "1", 1);
		setenv("BPFTIME_GLOBAL_SHM_NAME", std::string(300, 'x').c_str(),
		       1);
		execl("/proc/self/exe", "bpftime_runtime_tests",
		      "[startup_failure_child]", (char *)nullptr);
		_exit(127);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	CHECK(WEXITSTATUS(status) == 0);
}

// Regression for the top-slot collision: fd-free standalone handles and
// local epoll indices hold no OS descriptor, so the kernel considers their
// numbers free and fcntl(F_DUPFD_CLOEXEC, min) can hand one of them out.
// The emulation must keep the two number spaces apart and must never
// close(2) an fd-free handle's number.
TEST_CASE("fd-free handles and host OS fds cannot clobber each other",
	  "[syscall-server][handle-fd][epoll]")
{
	reservation_shm_fixture fixture;
	syscall_context ctx;
	// Standalone slots sit near the top of the 6144-entry handler table;
	// widen the process fd limit so the kernel can actually place a
	// descriptor at those numbers (the default soft limit may be 1024).
	struct rlimit old_limit {};
	REQUIRE(getrlimit(RLIMIT_NOFILE, &old_limit) == 0);
	struct rlimit wide_limit = old_limit;
	if (wide_limit.rlim_cur < 8192) {
		wide_limit.rlim_cur =
			std::min<rlim_t>(8192, wide_limit.rlim_max);
		REQUIRE(setrlimit(RLIMIT_NOFILE, &wide_limit) == 0);
	}
	// Raw runtime allocation in this process only talks to the registry
	// through these hooks; the syscall server installs the same hooks in
	// start_up().
	bpftime_install_handle_slot_hooks();
	// Production ordering: syscall-server startup (and its session
	// generation, which resets per-session epoll/registry state) happens
	// before any handle is created. Force the same ordering here instead
	// of letting the first mocked call start a session that wipes the
	// objects created below.
	REQUIRE(ctx.try_startup());

	SECTION("F_DUPFD_CLOEXEC skips a standalone epoll top slot")
	{
		const int epfd = bpftime_epoll_create();
		REQUIRE(epfd >= 3);
		// A local epoll reserves no OS descriptor.
		REQUIRE(fcntl(epfd, F_GETFD) == -1);
		REQUIRE(bpftime_is_epoll_handler(epfd));

		// The kernel would otherwise return epfd itself (the lowest
		// free number >= epfd); the emulation must skip the owned
		// slot and keep looking above it.
		errno = 0;
		const int dup = (int)ctx.handle_fcntl(
			STDERR_FILENO, F_DUPFD_CLOEXEC, epfd);
		REQUIRE(dup >= 0);
		REQUIRE(dup > epfd);
		REQUIRE(bpftime_is_epoll_handler(epfd));

		// Closing the ordinary host descriptor leaves the epoll
		// handle intact.
		REQUIRE(ctx.handle_close(dup) == 0);
		REQUIRE(bpftime_is_epoll_handler(epfd));
		REQUIRE(fcntl(epfd, F_GETFD) == -1);

		// Now place a real host descriptor on the epoll's number and
		// close the fd-free epoll: the host descriptor must survive
		// because the close path never calls close(2) for an
		// fd-free handle.
		const int probe = (int)fcntl(STDERR_FILENO,
					     F_DUPFD_CLOEXEC, epfd);
		REQUIRE(probe == epfd);
		REQUIRE(ctx.handle_close(epfd) == 0);
		REQUIRE_FALSE(bpftime_is_epoll_handler(epfd));
		REQUIRE(fcntl(probe, F_GETFD) >= 0);
		REQUIRE(close(probe) == 0);
	}

	SECTION("standalone shm slots get the same ownership protection")
	{
		bpftime::bpf_map_attr shm_attr {
			.type = BPF_MAP_TYPE_ARRAY,
			.key_size = sizeof(uint32_t),
			.value_size = sizeof(uint64_t),
			.max_ents = 1
		};
		const int map_fd =
			bpftime_maps_create(-1, "slot_collision_map", shm_attr);
		REQUIRE(map_fd >= 3);
		REQUIRE(fcntl(map_fd, F_GETFD) == -1);
		REQUIRE(bpftime_handle_slot_is_fd_free(map_fd));

		errno = 0;
		const int dup = (int)ctx.handle_fcntl(
			STDERR_FILENO, F_DUPFD_CLOEXEC, map_fd);
		REQUIRE(dup >= 0);
		REQUIRE(dup > map_fd);

		// Closing the standalone map releases only the shared-memory
		// slot; the unrelated host dup at another number stays open.
		REQUIRE(ctx.handle_close(map_fd) == 0);
		REQUIRE_FALSE(bpftime_handle_slot_is_fd_free(map_fd));
		REQUIRE(fcntl(dup, F_GETFD) >= 0);

		// Once released, the number is an ordinary host descriptor
		// again and a mocked close reaches the real close(2).
		const int probe = (int)fcntl(dup, F_DUPFD_CLOEXEC, map_fd);
		REQUIRE(probe == map_fd);
		REQUIRE(ctx.handle_close(probe) == 0);
		REQUIRE(fcntl(probe, F_GETFD) == -1);
		REQUIRE(close(dup) == 0);
	}
	(void)setrlimit(RLIMIT_NOFILE, &old_limit);
}
#endif
