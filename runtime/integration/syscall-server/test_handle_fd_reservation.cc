#include <ebpf-vm.h>
/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 *
 * Regression tests for mocked BPF handle fd reservation.
 *
 * The syscall server backs a handle slot with a cloexec /dev/null
 * descriptor >= 3 and never creates a temp file. Standalone libruntime
 * calls (fd == -1) only reserve a shared-memory slot and never open an
 * OS descriptor. BPF_RAW_TRACEPOINT_OPEN keeps a regular-file backing on
 * purpose; see the fstat() contract in test_system_analysis_ptregs.cpp.
 */
#include "catch2/catch_test_macros.hpp"
#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "syscall_context.hh"
#include "syscall_server_utils.hh"
#include <sys/ioctl.h>
#include "local_epoll.h"
#include <algorithm>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <iterator>
#include <linux/bpf.h>
#include <string>
#include <sys/syscall.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>
#include "test_fixtures.hh"

namespace
{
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
	return static_cast<std::size_t>(std::distance(
		std::filesystem::directory_iterator("/proc/self/fd", ec),
		std::filesystem::directory_iterator()));
}

// Verify the automatic-allocation guarantee from both close orders for a
// reserved handle slot: an unrelated host descriptor can never steal the
// slot number while the handle is alive, and once the handle closes the
// number returns to the host. is_handle(slot) reports whether the bpftime
// handler at the slot is still live, so the same checks cover map slots
// and standalone local epoll slots.
template <typename IsHandle>
void require_slot_protected_from_host_fds(syscall_context &ctx, int slot,
					  IsHandle &&is_handle)
{
	// The slot is backed by a real cloexec /dev/null descriptor.
	REQUIRE(fd_is_cloexec(slot));
	REQUIRE(fd_backing_path(slot) == "/dev/null");

	// The kernel cannot return the reserved number from an F_DUPFD
	// allocation starting at that number.
	const int plain = (int)fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, slot);
	REQUIRE(plain >= 0);
	REQUIRE(plain != slot);

	// Host closes first: tearing down an unrelated descriptor must
	// leave the bpftime handle and its descriptor alive.
	REQUIRE(ctx.handle_close(plain) == 0);
	REQUIRE(is_handle(slot));
	REQUIRE(fcntl(slot, F_GETFD) >= 0);

	// Bpftime closes first: the slot's descriptor goes with it and
	// the number becomes available to the host again.
	REQUIRE(ctx.handle_close(slot) == 0);
	REQUIRE_FALSE(is_handle(slot));
	REQUIRE(fcntl(slot, F_GETFD) == -1);
	const int probe = (int)fcntl(STDERR_FILENO, F_DUPFD_CLOEXEC, slot);
	REQUIRE(probe == slot);
	REQUIRE(close(probe) == 0);
}
} // namespace

TEST_CASE("mocked bpf handles reserve cloexec /dev/null fds without temp files",
	  "[syscall-server][handle-fd]")
{
	scoped_test_shm fixture("bpftime_test_r3");
	syscall_context ctx;

	const auto before = snapshot_mock_tmp_entries();
	ebpf_inst return_insns[2] = {
		{ .code = (uint8_t)(BPF_ALU64 | BPF_MOV | BPF_K),
		  .dst_reg = BPF_REG_0, .src_reg = 0, .off = 0, .imm = 0 },
		{ .code = (uint8_t)(BPF_JMP | BPF_EXIT), .dst_reg = 0,
		  .src_reg = 0, .off = 0, .imm = 0 },
	};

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
		for (auto cmd :
		     { BPF_MAP_UPDATE_ELEM, BPF_MAP_DELETE_ELEM,
		       BPF_MAP_LOOKUP_AND_DELETE_ELEM, BPF_MAP_GET_NEXT_KEY,
		       BPF_MAP_UPDATE_BATCH }) {
			union bpf_attr op {
			};
			if (cmd == BPF_MAP_UPDATE_BATCH)
				op.batch.map_fd = map_fd;
			else
				op.map_fd = map_fd;
			errno = EDOM;
			const auto rc = ctx.handle_sysbpf(cmd, &op, sizeof(op));
			const int error = errno;
			CHECK(rc == -1);
			CHECK(error == ENOENT);
		}
	}

	SECTION("standalone fd == -1 reserves pure shm slots without OS fds")
	{
		// Sections share one process, so an earlier section may have
		// installed the syscall-server hooks. Standalone libruntime
		// runs with both hooks null.
		bpftime_fd_hooks(nullptr,nullptr,nullptr);
		scope_exit restore_hooks(
			[&] { ctx.install_handle_fd_hooks(); });
		const auto shm_attr = make_test_array_map_attr(1);
		const std::size_t fds_before = count_open_fds();
		int map_fd = bpftime_maps_create(-1, "slot_map", shm_attr);
		REQUIRE(map_fd >= 3);
		int prog_fd = bpftime_progs_create(-1, return_insns, 2,
						   "slot_prog",
						   BPF_PROG_TYPE_KPROBE);
		REQUIRE(prog_fd >= 3);
		REQUIRE(prog_fd != map_fd);
		// Neither creation nor closing touches the OS fd table.
		REQUIRE(count_open_fds() == fds_before);
		bpftime_close(map_fd);
		bpftime_close(prog_fd);
		REQUIRE(count_open_fds() == fds_before);
	}

	SECTION("BPF_PROG_LOAD")
	{
		char license[] = "MIT";
		for (auto kind : { BPF_PROG_TYPE_KPROBE,
				   BPF_PROG_TYPE_PERF_EVENT,
				   BPF_PROG_TYPE_TRACEPOINT }) {
			union bpf_attr attr {};
			attr.prog_type = kind;
			attr.insn_cnt = 2;
			attr.insns = (uint64_t)(uintptr_t)return_insns;
			attr.license = (uint64_t)(uintptr_t)license;
			int prog_fd = (int)ctx.handle_sysbpf(
				BPF_PROG_LOAD, &attr, sizeof(attr));
			require_reserved_handle(prog_fd);
			auto *program=bpftime_handler(prog_fd,3);REQUIRE(program);
			REQUIRE(static_cast<uint32_t>(program->ty) == attr.prog_type);
			REQUIRE(ctx.handle_close(prog_fd) == 0);
		}
	}

	SECTION("uprobe SET_BPF releases its reserved link on perf close")
	{
		union bpf_attr prog{};
		prog.prog_type = BPF_PROG_TYPE_KPROBE;
		prog.insn_cnt = 2;
		prog.insns = reinterpret_cast<uintptr_t>(return_insns);
		int bpf = ctx.handle_sysbpf(BPF_PROG_LOAD, &prog, sizeof(prog));
		REQUIRE(bpf >= 0);
		perf_event_attr attr{};
		attr.type = bpftime::determine_uprobe_perf_type();
		std::string path(bpftime::BPFTIME_LONG_NAME_LEN - 1, 'x');
		path.front() = '/';
		attr.config1 = reinterpret_cast<uintptr_t>(path.c_str());
		int fd = ctx.handle_perfevent(&attr, getpid(), -1, -1, 0);
		require_reserved_handle(fd);
		const auto *perf=bpftime_handler(fd,4);REQUIRE(perf);
        REQUIRE(perf->spill>=0);
        REQUIRE(bpftime_handler_name(fd)==path);
        const auto before_attach = count_open_fds();
		errno = EBUSY;
		REQUIRE(ctx.handle_ioctl(fd, PERF_EVENT_IOC_SET_BPF, -1) == -1);
		CHECK(errno == ENOENT);
		CHECK(count_open_fds() == before_attach);
		REQUIRE(ctx.handle_ioctl(fd, PERF_EVENT_IOC_SET_BPF, bpf) == 0);
		CHECK(count_open_fds() == before_attach + 1);
		int link = bpftime_next_live(0);
		while (link >= 0 &&
		       !bpftime_handler(link,2))
			link = bpftime_next_live(link + 1);
		REQUIRE(link >= 0);
		require_reserved_handle(link);
		CHECK(bpftime_handler(link,0));
		// A caller-visible link on the same target still owns its fd.
		union bpf_attr link_attr{};
		link_attr.link_create.prog_fd = bpf;
		link_attr.link_create.target_fd = fd;
		link_attr.link_create.attach_type = BPF_PERF_EVENT;
		int visible = ctx.handle_sysbpf(BPF_LINK_CREATE, &link_attr,
						sizeof(link_attr));
		require_reserved_handle(visible);
		REQUIRE(ctx.handle_close(fd) == 0);
		require_reserved_handle(visible);
		REQUIRE(ctx.handle_close(visible) == 0);
		CHECK(count_open_fds() == before_attach - 1);
		CHECK(fcntl(link, F_GETFD) == -1);
		CHECK_FALSE(bpftime_handler(link,0));
		CHECK_FALSE(bpftime_handler(fd,4));
		REQUIRE(ctx.handle_close(bpf) == 0);

		path += 'x';
		attr.config1 = reinterpret_cast<uintptr_t>(path.c_str());
		const auto before_error = count_open_fds();
		errno = EBUSY;
		const int rc = ctx.handle_perfevent(&attr, getpid(), -1, -1, 0);
		const int error = errno;
		CHECK(rc == -1);
		CHECK(error == ENAMETOOLONG);
		CHECK(count_open_fds() == before_error);
	}

	SECTION("BPF_LINK_CREATE reservation happens before validation")
	{
		// Reservation runs before validation, so the rejected call
		// releases the reserved fd without a temp-file dentry.
		union bpf_attr attr {};
		attr.link_create.prog_fd = (uint32_t)-1;
		attr.link_create.target_fd = (uint32_t)-1;
		attr.link_create.attach_type = BPF_PERF_EVENT;
		REQUIRE(ctx.handle_sysbpf(BPF_LINK_CREATE, &attr,
					   sizeof(attr)) == -1);
	}

	// BPF_RAW_TRACEPOINT_OPEN keeps an unlinked regular-file backing so
	// fstat() distinguishes it; see test_system_analysis_ptregs.cpp.

	const auto after = snapshot_mock_tmp_entries();
	for (const auto &name : after) {
		// Pre-existing entries from other processes are allowed.
		REQUIRE(std::find(before.begin(), before.end(), name) !=
			before.end());
	}
}

TEST_CASE("handle reservation moves low fds above fd 2",
	  "[syscall-server][handle-fd]")
{
	scoped_test_shm fixture("bpftime_test_r3");
	// One child covers both contracts: with stdin/stdout closed, a
	// reserved handle relocates above fd 2 and standalone slots stay
	// >= 3 without touching the OS fd table. stderr stays for diagnostics.
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		syscall_context ctx;
		close(STDIN_FILENO);
		close(STDOUT_FILENO);

		union bpf_attr attr {};
		int btf_fd = (int)ctx.handle_sysbpf(BPF_BTF_LOAD, &attr,
						       sizeof(attr));
		bool btf_ok = btf_fd >= 3 && fd_is_cloexec(btf_fd) &&
			      fd_backing_path(btf_fd) == "/dev/null" &&
			      fcntl(STDIN_FILENO, F_GETFD) == -1 &&
			      fcntl(STDOUT_FILENO, F_GETFD) == -1;
		if (btf_fd >= 0)
			(void)ctx.handle_close(btf_fd);

		const auto shm_attr = make_test_array_map_attr(1);
		int map_fd = bpftime_maps_create(-1, "r3_stdin_closed",
						 shm_attr);
		if (map_fd >= 0)
			bpftime_close(map_fd);

		_exit(btf_ok && map_fd >= 3 ? 0 : 1);
	}
	require_child_exits_ok(pid);
}
TEST_CASE("Array-of-maps rejects flags before resolving an inner descriptor",
	  "[syscall-server][map_in_map_flags]")
{
	scoped_test_shm fixture("bpftime_test_r3");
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

TEST_CASE("Hash-of-maps releases owned fds for full-length keys",
	  "[syscall-server][map_in_map_cleanup]")
{
	scoped_test_shm fixture("bpftime_test_r3");
	syscall_context ctx;
	union bpf_attr a{};
	a.map_type = BPF_MAP_TYPE_ARRAY;
	a.key_size = a.value_size = sizeof(uint32_t);
	a.max_entries = 2;
	int inner = ctx.handle_sysbpf(BPF_MAP_CREATE, &a, sizeof(a));
	REQUIRE(inner >= 0);
	const auto before = count_open_fds();
	uint8_t key[512] = {};
	a.map_type = BPF_MAP_TYPE_HASH_OF_MAPS;
	a.key_size = sizeof(key);
	a.inner_map_fd = inner;
	a.map_flags = BPF_F_WRONLY;
	int outer = ctx.handle_sysbpf(BPF_MAP_CREATE, &a, sizeof(a));
	REQUIRE(outer >= 0);
	a = {};
	a.map_fd = outer;
	a.key = reinterpret_cast<uintptr_t>(key);
	a.value = reinterpret_cast<uintptr_t>(&inner);
	auto call = [&](int cmd) {
		return ctx.handle_sysbpf(cmd, &a, sizeof(a));
	};
	REQUIRE(call(BPF_MAP_UPDATE_ELEM) == 0);
	CHECK(call(BPF_MAP_LOOKUP_ELEM) == -1);
	CHECK(errno == EPERM);
	a.next_key = a.key;
	CHECK(call(BPF_MAP_GET_NEXT_KEY) == -1);
	CHECK(errno == EPERM);
	a.value = reinterpret_cast<uintptr_t>(&inner);
	REQUIRE(call(BPF_MAP_UPDATE_ELEM) == 0);
	CHECK(count_open_fds() == before + 2);
	REQUIRE(call(BPF_MAP_DELETE_ELEM) == 0);
	CHECK(count_open_fds() == before + 1);
	for (int i = 0; i < 2; ++i) {
		key[sizeof(key) - 1] = i;
		REQUIRE(call(BPF_MAP_UPDATE_ELEM) == 0);
	}
	REQUIRE(ctx.handle_close(outer) == 0);
	CHECK(count_open_fds() == before);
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
		execl("/proc/self/exe", "bpftime_syscall_server_tests",
		      "[startup_failure_child]", (char *)nullptr);
		_exit(127);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	CHECK(WEXITSTATUS(status) == 0);
}

// Regression for the host-closes-first collision: with a syscall server
// active every bpftime handle keeps a real kernel descriptor on its slot
// number for its whole lifetime, so automatic allocation (open(2),
// fcntl(F_DUPFD)/F_DUPFD_CLOEXEC, dup(2), socket(2), pipe(2)) cannot hand
// the number to another descriptor, in either close order. Explicit
// dup2(2)/dup3(2) replacement onto the open number follows normal OS
// semantics and is outside the automatic-allocation guarantee.
TEST_CASE("reserved handle descriptors and host OS fds never collide",
	  "[syscall-server][handle-fd][epoll]")
{
	scoped_test_shm fixture("bpftime_test_r3");
	syscall_context ctx;
	// Widen the fd limit so the kernel can place descriptors at the high
	// numbers the handler table allocates from.
	struct rlimit old_limit {};
	REQUIRE(getrlimit(RLIMIT_NOFILE, &old_limit) == 0);
	struct rlimit wide_limit = old_limit;
	if (wide_limit.rlim_cur < 8192) {
		wide_limit.rlim_cur =
			std::min<rlim_t>(8192, wide_limit.rlim_max);
		REQUIRE(setrlimit(RLIMIT_NOFILE, &wide_limit) == 0);
	}
	REQUIRE(ctx.try_startup());
	ctx.install_handle_fd_hooks();

	const auto shm_attr = make_test_array_map_attr(1);

	SECTION("F_DUPFD_CLOEXEC skips a reserved map slot in both orders")
	{
		const int map_fd =
			bpftime_maps_create(-1, "collision_map", shm_attr);
		REQUIRE(map_fd >= 3);
		REQUIRE(bpftime_is_map_fd(map_fd));
		require_slot_protected_from_host_fds(ctx, map_fd, [](int fd) {
			return bpftime_is_map_fd(fd);
		});
	}

	SECTION("a reserved standalone epoll slot gets the same protection")
	{
		const int epfd = bpftime_epoll_create();
		REQUIRE(epfd >= 3);
		REQUIRE(bpftime_is_epoll_handler(epfd));
		require_slot_protected_from_host_fds(ctx, epfd, [](int fd) {
			return bpftime_is_epoll_handler(fd) == 1;
		});
	}

	SECTION("dup2 and dup3 retire epoll before installing a map alias")
	{
		const int ring = bpftime_maps_create(
			-1, "dup_ring", { .type = BPF_MAP_TYPE_RINGBUF,
					   .max_ents = (uint32_t)getpagesize() });
		REQUIRE(ring >= 3);
		for (long call : {
#ifdef SYS_dup2
			     SYS_dup2,
#endif
			     SYS_dup3 }) {
			CAPTURE(call);
			const int ep = ctx.handle_epoll_create1(0);
			REQUIRE(ep >= 0);
			REQUIRE(bpftime_add_ringbuf_fd_to_epoll(
					ring, ep, { .u64 = 7 }) == 0);
			REQUIRE(bpftime_posix(call, ring, ep, 0) == ep);
			REQUIRE(bpftime_is_ringbuf_map(ep));
			REQUIRE(ctx.handle_close(ep) == 0);
			// A live map masks stale epoll state until its alias closes.
			REQUIRE_FALSE(bpftime_is_epoll_handler(ep));
			REQUIRE(bpftime_epoll_create_at(ep) == ep);
			REQUIRE(bpftime_local_epoll_close(ep));
		}
		REQUIRE(ctx.handle_close(ring) == 0);
	}

	SECTION("a failed creation releases its reserved descriptor")
	{
		// map_init rejects this value_size after the slot is picked.
		bpftime::bpf_map_attr bad_attr{
			.type = BPF_MAP_TYPE_ARRAY_OF_MAPS,
			.key_size = sizeof(uint32_t),
			.value_size = sizeof(uint64_t),
			.max_ents = 1
		};
		const std::size_t fds_before = count_open_fds();
		REQUIRE(bpftime_maps_create(-1, "bad_outer", bad_attr) < 0);
		// The reserved /dev/null descriptor is closed on failure.
		REQUIRE(count_open_fds() == fds_before);

		// A later creation works and its slot is cleaned normally.
		const int map_fd =
			bpftime_maps_create(-1, "good_after_bad", shm_attr);
		REQUIRE(map_fd >= 3);
		REQUIRE(ctx.handle_close(map_fd) == 0);
		REQUIRE(count_open_fds() == fds_before);
	}
	(void)setrlimit(RLIMIT_NOFILE, &old_limit);
}
#endif
