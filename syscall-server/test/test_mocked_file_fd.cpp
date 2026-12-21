/* SPDX-License-Identifier: MIT */
#include "catch2/catch_test_macros.hpp"
#include <catch2/generators/catch_generators.hpp>

#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "platform_utils.hpp"
#if defined(__x86_64__) || defined(__aarch64__)
#include "synthetic_kallsyms.hpp"
#endif
#include "syscall_context.hpp"
#include "syscall_server_utils.hpp"
#include "seccomp_bpf_compat.hpp"
#include "test_fixtures.hpp"
#include "log_output.h"
#include <cstddef>
#include <cstring>
#include <cerrno>
#include <fcntl.h>
#include <filesystem>
#include <linux/bpf.h>
#include <linux/filter.h>
#include <linux/perf_event.h>
#include <linux/seccomp.h>
#include <linux/stat.h>
#include <pthread.h>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace
{
#if defined(__x86_64__) || defined(__aarch64__)
struct analysis_value {
	uint64_t address;
	uint32_t pid;
	int32_t error;
	uint8_t code[128];
};
#endif

constexpr const char *UPROBE_TYPE_VIRTUAL_PATH =
	"/sys/bus/event_source/devices/uprobe/type";
constexpr const char *KPROBE_TYPE_VIRTUAL_PATH =
	"/sys/bus/event_source/devices/kprobe/type";
} // namespace

TEST_CASE("A full console pipe cannot block a log drain", "[syscall-server][log]")
{
	scoped_test_shm fixture("bpftime-log-pipe");
	const auto child = fork_with_captured_output();
	if (child.pid == 0) {
		alarm(2);
		const int flags = fcntl(STDERR_FILENO, F_GETFL);
		const int capacity = fcntl(STDERR_FILENO, F_GETPIPE_SZ);
		if (flags < 0 || (flags & O_NONBLOCK) || capacity <= 0)
			_exit(1);
		std::string fill(capacity, 'x');
		if (write(STDERR_FILENO, fill.data(), capacity) != capacity)
			_exit(2);
		bpftime::log_output::setup("console");
		bpftime_log_emit(-1, "full", 4);
		bpftime::log_output::bpftime_log_drain();
		if (!bpftime::log_output::bpftime_log_enabled.load() ||
		    fcntl(STDERR_FILENO, F_GETFL) != flags)
			_exit(3);
		_exit(0);
	}
	// Keep the reader open but consume nothing until the writer returns.
	scope_exit cleanup([&] { close(child.read_end); });
	require_child_exits_ok(child.pid);
}

TEST_CASE("Server activity drains logs and shutdown flushes the rest",
	  "[syscall-server][log]")
{
	scoped_test_shm fixture("bpftime-log-delivery");
	const auto child = fork_with_captured_output();
	if (child.pid == 0) {
		bpftime::log_output::setup("console");
		bpftime_log_emit(-1, "active", 6);
		sigset_t before, after;
		if (pthread_sigmask(SIG_SETMASK, nullptr, &before))
			_exit(2);
		bpftime::log_output::bpftime_log_drain();
		if (pthread_sigmask(SIG_SETMASK, nullptr, &after) ||
		    sigismember(&before, SIGPIPE) != sigismember(&after, SIGPIPE))
			_exit(3);
		if (write(STDOUT_FILENO, "/", 1) != 1)
			_exit(1);
		bpftime_log_emit(-1, "exit", 4);
		bpftime::log_output::bpftime_log_drain(true);
		_exit(0);
	}
	scope_exit cleanup([&] { close(child.read_end); });
	require_child_exits_ok(child.pid);
	CHECK(read_pipe_until_eof(child.read_end) == "active/exit");
}

TEST_CASE("Startup logging skips a busy drain without losing staged records",
	  "[syscall-server][log]")
{
	const auto child = fork_with_captured_output();
	if (child.pid == 0) {
		bpftime_destroy_global_shm();
		bpftime::log_output::setup("console");
		spdlog::info("first");
		bpftime::log_output::bpftime_log_busy.store(true);
		spdlog::info("busy");
		bpftime::log_output::bpftime_log_busy.store(false);
		spdlog::info("last");
		bpftime::log_output::bpftime_log_drain();
		_exit(0);
	}
	scope_exit cleanup([&] { close(child.read_end); });
	require_child_exits_ok(child.pid);
	CHECK(read_pipe_until_eof(child.read_end) == "[info] first\n[info] last\n");
}

TEST_CASE("A disconnected console cannot signal the caller", "[syscall-server][log]")
{
	const bool socket = GENERATE(false, true);
	scoped_test_shm fixture("bpftime-log-disconnect");
	const pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		int pair[2];
		if ((socket ? socketpair(AF_UNIX, SOCK_STREAM, 0, pair) : pipe(pair)) ||
		    dup2(pair[1], STDERR_FILENO) < 0)
			_exit(1);
		close(pair[0]);
		sigset_t mask;
		sigemptyset(&mask);
		sigaddset(&mask, SIGPIPE);
		if (signal(SIGPIPE, SIG_DFL) == SIG_ERR ||
		    pthread_sigmask(SIG_UNBLOCK, &mask, nullptr))
			_exit(2);
		bpftime::log_output::setup("console");
		if (!bpftime::log_output::bpftime_log_enabled.load())
			_exit(3);
		bpftime_log_emit(-1, "closed", 6);
		errno = EDOM;
		bpftime::log_output::bpftime_log_drain();
		_exit(errno == EDOM ? 0 : 4);
	}
	require_child_exits_ok(child);
}

TEST_CASE("Failed log reopen during rotation preserves caller errno",
	  "[syscall-server][log]")
{
	scoped_test_shm fixture("bpftime-log-rotate");
	char path[] = "/tmp/bpftime-rotate-XXXXXX";
	const int file = mkstemp(path);
	REQUIRE(file >= 0);
	const std::string backup = std::string(path) + ".1";
	scope_exit cleanup([&] {
		close(file);
		unlink(path);
		unlink(backup.c_str());
	});
	REQUIRE(ftruncate(file, (5 << 20)) == 0);
	const pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		bpftime::log_output::setup(path);
		bpftime_log_emit(-1, "x", 1);
		// Renames can still succeed, but reopening must fail with EMFILE.
		const rlimit limit{ 0, 0 };
		if (setrlimit(RLIMIT_NOFILE, &limit))
			_exit(1);
		errno = EDOM;
		bpftime::log_output::bpftime_log_drain();
		if (errno != EDOM || bpftime::log_output::bpftime_log_enabled.load())
			_exit(2);
		_exit(0);
	}
	require_child_exits_ok(child);
	CHECK(access(backup.c_str(), F_OK) == 0);
}

TEST_CASE("Regular files receive live batches and the final log records",
	  "[syscall-server][log]")
{
	const bool redirect = GENERATE(false, true);
	scoped_test_shm fixture("bpftime-log-file");
	char path[] = "/tmp/bpftime-log-XXXXXX";
	const int file = mkstemp(path);
	REQUIRE(file >= 0);
	scope_exit cleanup([&] {
		close(file);
		unlink(path);
	});

	std::string expected;
	for (int i = 0; i < 200; ++i)
		expected += char('A' + i % 26);
	const pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		if (redirect && dup2(file, STDERR_FILENO) < 0)
			_exit(1);
		bpftime::log_output::setup(redirect ? "console" : path);
		for (size_t i = 0; i < expected.size(); ++i) {
			bpftime_log_emit(-1, &expected[i], 1);
			if ((i + 1) % 64 == 0) {
				bpftime::log_output::bpftime_log_drain();
				struct stat st;
				if (fstat(file, &st) || st.st_size != off_t(i + 1))
					_exit(2);
			}
		}
		bpftime::log_output::bpftime_log_drain(true);
		_exit(0);
	}
	require_child_exits_ok(child);
	REQUIRE(lseek(file, 0, SEEK_SET) == 0);
	CHECK(read_pipe_until_eof(file) == expected);
}

TEST_CASE("cached real-file synthetic files and synthetic tpbase completion",
	  "[syscall-server][mock-file][system-analysis]")
{
	scoped_test_shm fixture("bpftime-mock-fd-test");
	syscall_context ctx;
	const std::string expected =
		std::to_string(MOCKED_UPROBE_TYPE_VALUE);
	int fd = ctx.handle_openat(
		AT_FDCWD, UPROBE_TYPE_VIRTUAL_PATH, O_RDONLY, 0);
	REQUIRE(fd >= 0);
	// A bare SYS_read (no libc interposition) reads the cached real file
	// through the ordinary kernel file path.
	char raw[32] = {};
	REQUIRE(syscall(SYS_read, fd, raw, sizeof(raw)) ==
		(long)expected.size());
	REQUIRE(expected == raw);
	// One kernel cursor: rewind makes the payload readable again.
	REQUIRE(lseek(fd, 0, SEEK_SET) == 0);
	REQUIRE(syscall(SYS_read, fd, raw, sizeof(raw)) ==
		(long)expected.size());
	REQUIRE(ctx.handle_close(fd) == 0);
#if defined(__x86_64__) || defined(__aarch64__)
	ctx.try_startup();
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_ADDRESS");
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET");
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_PTREGS_OFFSET");
	unsetenv("BPFTIME_RUN_WITH_KERNEL");
	bpftime::bpf_map_attr attr{
		.type = BPF_MAP_TYPE_ARRAY, .key_size = sizeof(uint32_t),
		.value_size = sizeof(analysis_value), .max_ents = 1
	};
	int map_fd = bpftime_maps_create(-1, "system_analysis", attr);
	REQUIRE(map_fd >= 0);
#if defined(__x86_64__)
	constexpr uint64_t addr =
		bpftime::SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR;
#elif defined(__aarch64__)
	constexpr uint64_t addr = bpftime::SYNTHETIC_ARM64_TLS_SET_ADDR;
#endif
	analysis_value value{ .address = addr, .pid = 4321 };
	uint32_t key = 0;
	REQUIRE(bpftime_map_update_elem(map_fd, &key, &value, 0) == 0);
	analysis_value result{};
	union bpf_attr lookup{
		.map_fd = (uint32_t)map_fd, .key = (uint64_t)&key,
		.value = (uint64_t)&result
	};
	REQUIRE(ctx.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &lookup,
				  sizeof(lookup)) == 0);
	REQUIRE(result.pid == 0);
	REQUIRE(result.address == 0);
	uint32_t off = 0;
#if defined(__x86_64__)
	REQUIRE(result.code[0] == 0x48);
	REQUIRE(result.code[1] == 0x89);
	REQUIRE(result.code[2] == 0xb7);
	memcpy(&off, &result.code[3], sizeof(off));
#elif defined(__aarch64__)
	uint32_t insn = 0;
	memcpy(&insn, result.code, sizeof(insn));
	REQUIRE(insn == (0xf9400000U |
			 (((bpftime_get_current_task_tpbase_offset() / 8U) &
			   0xfffU)
			  << 10)));
	off = (uint32_t)bpftime_get_current_task_tpbase_offset();
#endif
	REQUIRE(off == (uint32_t)bpftime_get_current_task_tpbase_offset());
#endif
}

TEST_CASE("synthetic files resolve to cached read-only real files",
	  "[syscall-server][mock-file][synthetic-fs]")
{
	scoped_test_shm fixture("bpftime-mock-fd-test");
	syscall_context ctx;
	const std::string expected =
		std::to_string(MOCKED_UPROBE_TYPE_VALUE);

	// Resolution materializes the backing file once inside a private
	// directory and keeps returning the same host path.
	auto first = bpftime::resolve_redirected_path(
		UPROBE_TYPE_VIRTUAL_PATH);
	REQUIRE(first.has_value());
	auto second = bpftime::resolve_redirected_path(
		UPROBE_TYPE_VIRTUAL_PATH);
	REQUIRE(second.has_value());
	REQUIRE(*first == *second);
	const auto synthetic_dir =
		std::filesystem::path(*first).parent_path();
	size_t entries = 0;
	for (const auto &entry :
	     std::filesystem::directory_iterator(synthetic_dir))
		++entries;
	REQUIRE(entries == 1);
	struct stat backing_st = {};
	REQUIRE(stat(first->c_str(), &backing_st) == 0);
	REQUIRE((backing_st.st_mode & 0777) == 0400);
	REQUIRE(S_ISREG(backing_st.st_mode));

	// Every open family reaches the same real file, and the returned
	// descriptor supports the ordinary kernel file operations.
	int at_fd = ctx.handle_openat(AT_FDCWD,
				      UPROBE_TYPE_VIRTUAL_PATH, O_RDONLY, 0);
	REQUIRE(at_fd >= 0);
	char buffer[32] = {};
	REQUIRE(pread(at_fd, buffer, expected.size(), 0) ==
		(ssize_t)expected.size());
	REQUIRE(expected == buffer);
	struct stat fd_st = {};
	REQUIRE(fstat(at_fd, &fd_st) == 0);
	REQUIRE(fd_st.st_size == (off_t)expected.size());
	void *mapping = mmap(nullptr, expected.size(), PROT_READ,
			     MAP_PRIVATE, at_fd, 0);
	REQUIRE(mapping != MAP_FAILED);
	REQUIRE(memcmp(mapping, expected.data(), expected.size()) == 0);
	REQUIRE(munmap(mapping, expected.size()) == 0);
	REQUIRE(ctx.handle_close(at_fd) == 0);

	int plain_fd = ctx.handle_open(UPROBE_TYPE_VIRTUAL_PATH, O_RDONLY, 0);
	REQUIRE(plain_fd >= 0);
	memset(buffer, 0, sizeof(buffer));
	REQUIRE(read(plain_fd, buffer, sizeof(buffer)) ==
		(ssize_t)expected.size());
	REQUIRE(expected == buffer);
	REQUIRE(ctx.handle_close(plain_fd) == 0);

	FILE *fp = ctx.handle_fopen(UPROBE_TYPE_VIRTUAL_PATH, "re");
	REQUIRE(fp != nullptr);
	REQUIRE(fileno(fp) >= 0);
	char fopen_buffer[32] = {};
	REQUIRE(fread(fopen_buffer, 1, expected.size(), fp) ==
		expected.size());
	REQUIRE(expected == fopen_buffer);
	REQUIRE(fclose(fp) == 0);

	// A raw syscall open/read pair (bypassing libc interposition) works
	// against the materialized host path as well.
	int raw_fd = (int)syscall(SYS_openat, AT_FDCWD, first->c_str(),
				  O_RDONLY | O_CLOEXEC);
	REQUIRE(raw_fd >= 0);
	char raw_buffer[32] = {};
	REQUIRE(syscall(SYS_read, raw_fd, raw_buffer, sizeof(raw_buffer)) ==
		(long)expected.size());
	REQUIRE(expected == raw_buffer);
	REQUIRE(syscall(SYS_close, raw_fd) == 0);

	// Metadata syscalls succeed on the redirected host path, including
	// the exact operations rootless loaders issue before opening.
	struct stat at_st = {};
	REQUIRE(fstatat(AT_FDCWD, first->c_str(), &at_st, 0) == 0);
	REQUIRE(S_ISREG(at_st.st_mode));
	struct statx stx = {};
	REQUIRE(syscall(SYS_statx, AT_FDCWD, first->c_str(), 0, STATX_ALL,
			&stx) == 0);
	REQUIRE((stx.stx_mask & STATX_MODE) != 0);
	REQUIRE(S_ISREG(stx.stx_mode));
	REQUIRE(faccessat(AT_FDCWD, first->c_str(), R_OK, 0) == 0);

	// A second virtual path reuses the same private directory instead of
	// allocating per-open temp files.
	auto kprobe = bpftime::resolve_redirected_path(
		KPROBE_TYPE_VIRTUAL_PATH);
	REQUIRE(kprobe.has_value());
	REQUIRE(std::filesystem::path(*kprobe).parent_path() ==
		synthetic_dir);
	size_t entries_after = 0;
	for (const auto &entry :
	     std::filesystem::directory_iterator(synthetic_dir))
		++entries_after;
	REQUIRE(entries_after == 2);
}

TEST_CASE("explicit BTF and kallsyms overrides redirect without copies",
	  "[syscall-server][mock-file][synthetic-fs]")
{
	char btf_template[] = "/tmp/bpftime-btf-override-XXXXXX";
	int btf_fd = mkstemp(btf_template);
	REQUIRE(btf_fd >= 0);
	REQUIRE(write(btf_fd, "BTF", 3) == 3);
	REQUIRE(close(btf_fd) == 0);
	scope_exit remove_btf([&] { unlink(btf_template); });
	setenv("BPFTIME_BTF_PATH", btf_template, 1);
	scope_exit unset_btf([&] { unsetenv("BPFTIME_BTF_PATH"); });
	auto btf = bpftime::resolve_redirected_path(
		"/sys/kernel/btf/vmlinux");
	REQUIRE(btf.has_value());
	REQUIRE(*btf == btf_template);
	// An empty value means "unset": no redirect, no generated copy.
	setenv("BPFTIME_BTF_PATH", "", 1);
	REQUIRE_FALSE(bpftime::resolve_redirected_path(
		"/sys/kernel/btf/vmlinux").has_value());

	char kallsyms_template[] = "/tmp/bpftime-kallsyms-override-XXXXXX";
	int kallsyms_fd = mkstemp(kallsyms_template);
	REQUIRE(kallsyms_fd >= 0);
	REQUIRE(write(kallsyms_fd, "0 T _stext\n", 11) == 11);
	REQUIRE(close(kallsyms_fd) == 0);
	scope_exit remove_kallsyms([&] { unlink(kallsyms_template); });
	setenv("BPFTIME_KALLSYMS_PATH", kallsyms_template, 1);
	scope_exit unset_kallsyms([&] { unsetenv("BPFTIME_KALLSYMS_PATH"); });
	auto kallsyms = bpftime::resolve_redirected_path("/proc/kallsyms");
	REQUIRE(kallsyms.has_value());
	REQUIRE(*kallsyms == kallsyms_template);
	setenv("BPFTIME_KALLSYMS_PATH", "", 1);
	auto without_override =
		bpftime::resolve_redirected_path("/proc/kallsyms");
	if (without_override)
		REQUIRE(*without_override != kallsyms_template);
}

TEST_CASE("synthetic fs private directory is removed at normal exit",
	  "[syscall-server][mock-file][synthetic-fs]")
{
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		auto resolved = bpftime::resolve_redirected_path(
			UPROBE_TYPE_VIRTUAL_PATH);
		if (!resolved)
			_exit(2);
		auto dir = std::filesystem::path(*resolved).parent_path();
		ssize_t written =
			write(pipefd[1], dir.c_str(), dir.string().size());
		(void)written;
		close(pipefd[1]);
		// exit() runs the atexit cleanup; _exit() would not.
		exit(0);
	}
	close(pipefd[1]);
	const std::string buffer = read_pipe_until_eof(pipefd[0]);
	const size_t total = buffer.size();
	close(pipefd[0]);
	require_child_exits_ok(child);
	REQUIRE(total > 0);
	std::error_code ec;
	REQUIRE_FALSE(
		std::filesystem::exists(std::filesystem::path(buffer), ec));
}

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("uprobe proc fd paths retain their backing file after close",
          "[syscall-server][uprobe][proc-fd]")
{
	scoped_test_shm fixture("bpftime-mock-fd-test");
	syscall_context ctx;
	int source_fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
	REQUIRE(source_fd >= 0);
	scope_exit close_source([&] {
		if (source_fd >= 0)
			close(source_fd);
	});
	const std::string proc_path =
		"/proc/self/fd/" + std::to_string(source_fd);
	const std::string backing = std::filesystem::read_symlink(proc_path);
	const bool use_proc_fd = GENERATE(false, true);
	const std::string path = use_proc_fd ? proc_path : backing;
	perf_event_attr attr = {};
	attr.type = (uint32_t)bpftime::determine_uprobe_perf_type();
	attr.config1 = (uint64_t)(uintptr_t)path.c_str();
	attr.config2 = 0x10;
	const int id = ctx.handle_perfevent(&attr, getpid(), -1, -1, 0);
	REQUIRE(id >= 0);
	REQUIRE(close(source_fd) == 0);
	source_fd = -1;
	auto *uprobe=bpftime_handler(id,4); REQUIRE(uprobe);
	REQUIRE(std::string(bpftime_handler_name(id)) == backing);
	REQUIRE(uprobe->id == getpid());
	REQUIRE(uprobe->value == attr.config2);
}
#endif

TEST_CASE("uprobe map_files EPERM fallback stores logical backing path",
	  "[rootless][map_files][uprobe]")
{
	char tmp_path[] = "/tmp/bpftime-uprobe-mf.XXXXXX";
	int tmp_fd = mkstemp(tmp_path);
	REQUIRE(tmp_fd >= 0);
	scope_exit cleanup([&] {
		close(tmp_fd);
		unlink(tmp_path);
	});
	REQUIRE(ftruncate(tmp_fd, 4096) == 0);
	void *mapping =
		mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, tmp_fd, 0);
	REQUIRE(mapping != MAP_FAILED);
	scope_exit unmap([&] { munmap(mapping, 4096); });

	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		{
			scoped_test_shm child_shm("bpftime-mock-fd-test");
			syscall_context ctx;
			const auto addr =
				(unsigned long long)(uintptr_t)mapping;
			char map_files[128];
			snprintf(map_files, sizeof(map_files),
				 "/proc/%d/map_files/%llx-%llx", (int)getpid(),
				 addr, addr + 4096ULL);
			struct sock_filter filter[] = {
				BPF_STMT(BPF_LD | BPF_W | BPF_ABS,
					 offsetof(struct seccomp_data, nr)),
				BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K,
					 SYS_readlinkat, 0, 1),
				BPF_STMT(BPF_RET | BPF_K,
					 SECCOMP_RET_ERRNO | EPERM),
				BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
			};
			struct sock_fprog prog = {
				(unsigned short)(sizeof(filter) /
						 sizeof(filter[0])),
				filter,
			};
			if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) != 0 ||
			    prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog) !=
				    0)
				_exit(2);
			perf_event_attr attr = {};
			attr.type = (uint32_t)
				bpftime::determine_uprobe_perf_type();
			attr.config1 = (uint64_t)(uintptr_t)map_files;
			attr.config2 = 0x10;
			int id = ctx.handle_perfevent(&attr, -1, 0, -1, 0);
			if (id < 0)
				_exit(3);
			const char *mod=bpftime_handler_name(id);if(!mod)_exit(4);
			(void)write(pipefd[1], mod, strlen(mod));
		}
		close(pipefd[1]);
		_exit(0);
	}
	close(pipefd[1]);
	const std::string resolved = read_pipe_until_eof(pipefd[0]);
	close(pipefd[0]);
	require_child_exits_ok(child);
	REQUIRE(resolved == tmp_path);
}

TEST_CASE("unavailable tracefs probe event lists are readable empty snapshots",
	  "[syscall-server][tracefs-event-lists]")
{
	const char *path = GENERATE(
		"/sys/kernel/tracing/kprobe_events",
		"/sys/kernel/tracing/uprobe_events",
		"/sys/kernel/debug/tracing/kprobe_events",
		"/sys/kernel/debug/tracing/uprobe_events");
	scoped_test_shm fixture("bpftime-mock-fd-test");
	syscall_context ctx;
	int native = open(path, O_RDONLY | O_CLOEXEC);
	if (native >= 0) {
		REQUIRE(close(native) == 0);
		CHECK_FALSE(bpftime::get_synthetic_file_content(path).has_value());
		return;
	}
	int fd = ctx.handle_openat(AT_FDCWD, path, O_RDONLY | O_CLOEXEC, 0);
	REQUIRE(fd >= 0);
	char byte = 0;
	CHECK(read(fd, &byte, 1) == 0);
	CHECK((fcntl(fd, F_GETFD) & FD_CLOEXEC) != 0);
	REQUIRE(close(fd) == 0);
	FILE *stream = ctx.handle_fopen(path, "re");
	REQUIRE(stream != nullptr);
	CHECK(fgetc(stream) == EOF);
	REQUIRE(fclose(stream) == 0);

	// Opening for writing must keep the native result, not expose a
	// writable cached snapshot. No command is written to a real tracefs.
	native = open(path, O_WRONLY | O_CLOEXEC);
	const int native_error = errno;
	fd = ctx.handle_open(path, O_WRONLY | O_CLOEXEC, 0);
	const int mock_error = errno;
	CHECK((fd >= 0) == (native >= 0));
	if (native < 0)
		CHECK(mock_error == native_error);
	else
		CHECK(close(native) == 0);
	if (fd >= 0)
		CHECK(close(fd) == 0);
}
#endif
