/* SPDX-License-Identifier: MIT */
#include "catch2/catch_test_macros.hpp"
#include <catch2/generators/catch_generators.hpp>

#if defined(__linux__)
#include "bpftime_shm.hpp"
#include "bpftime_shm_internal.hpp"
#include "handler/handler_manager.hpp"
#if defined(__x86_64__) || defined(__aarch64__)
#include "synthetic_kallsyms.hpp"
#include "bpftime_thread_ctx.hpp"
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <atomic>
#include <thread>
#include <vector>
#endif
#include "syscall_context.hpp"
#include "syscall_server_utils.hpp"
#include "seccomp_bpf_compat.hpp"
#include <boost/scope_exit.hpp>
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
#include <string>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

namespace
{
struct shm_fixture {
	shm_fixture()
	{
		setenv("BPFTIME_GLOBAL_SHM_NAME",
		       ("bpftime-mock-fd-test-" +
			std::to_string(getpid()))
			       .c_str(),
		       1);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~shm_fixture()
	{
		bpftime_destroy_global_shm();
		bpftime_remove_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_NO_CREATE);
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	}
};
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

TEST_CASE("cached real-file synthetic files and synthetic tpbase completion",
	  "[syscall-server][mock-file][system-analysis]")
{
	shm_fixture fixture;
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
	shm_fixture fixture;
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
	BOOST_SCOPE_EXIT_ALL(&) { unlink(btf_template); };
	setenv("BPFTIME_BTF_PATH", btf_template, 1);
	BOOST_SCOPE_EXIT_ALL(&) { unsetenv("BPFTIME_BTF_PATH"); };
	auto btf = bpftime::resolve_redirected_path(
		"/sys/kernel/btf/vmlinux");
	REQUIRE(btf.has_value());
	REQUIRE(*btf == btf_template);
	// An empty value means "unset". Without an override the path is only
	// redirected when the host BTF is unreadable, where the generator
	// serves the aligned synthetic fallback; a readable host file passes
	// through untouched.
	setenv("BPFTIME_BTF_PATH", "", 1);
	auto fallback =
		bpftime::resolve_redirected_path("/sys/kernel/btf/vmlinux");
	if (access("/sys/kernel/btf/vmlinux", R_OK) == 0)
		REQUIRE_FALSE(fallback.has_value());
	else
		REQUIRE(fallback.has_value());

	char kallsyms_template[] = "/tmp/bpftime-kallsyms-override-XXXXXX";
	int kallsyms_fd = mkstemp(kallsyms_template);
	REQUIRE(kallsyms_fd >= 0);
	REQUIRE(write(kallsyms_fd, "0 T _stext\n", 11) == 11);
	REQUIRE(close(kallsyms_fd) == 0);
	BOOST_SCOPE_EXIT_ALL(&) { unlink(kallsyms_template); };
	setenv("BPFTIME_KALLSYMS_PATH", kallsyms_template, 1);
	BOOST_SCOPE_EXIT_ALL(&) { unsetenv("BPFTIME_KALLSYMS_PATH"); };
	auto kallsyms = bpftime::resolve_redirected_path("/proc/kallsyms");
	REQUIRE(kallsyms.has_value());
	REQUIRE(*kallsyms == kallsyms_template);
	setenv("BPFTIME_KALLSYMS_PATH", "", 1);
	auto without_override =
		bpftime::resolve_redirected_path("/proc/kallsyms");
	if (without_override)
		REQUIRE(*without_override != kallsyms_template);
}

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("Synthetic vmlinux BTF matches the fixed task struct layout",
	  "[syscall-server][mock-file][synthetic-fs]")
{
	std::string blob = bpftime::emit_synthetic_vmlinux_btf();
	char synth_path[] = "/tmp/bpftime-synth-btf-XXXXXX";
	int fd = mkstemp(synth_path);
	REQUIRE(fd >= 0);
	BOOST_SCOPE_EXIT_ALL(&)
	{
		unlink(synth_path);
	};
	REQUIRE(write(fd, blob.data(), blob.size()) ==
		static_cast<ssize_t>(blob.size()));
	REQUIRE(close(fd) == 0);
	struct btf *btf = btf__parse_raw(synth_path);
	REQUIRE(libbpf_get_error(btf) == 0);
	using task = bpftime::bpftime_task_struct;
	const int tid =
		btf__find_by_name_kind(btf, "task_struct", BTF_KIND_STRUCT);
	REQUIRE(tid > 0);
	REQUIRE(btf__resolve_size(btf, tid) == (int)sizeof(task));
	auto member = [&](int id, const char *name, int *to = nullptr) -> long {
		const auto *t = btf__type_by_id(btf, id);
		const auto *m = reinterpret_cast<const btf_member *>(t + 1);
		for (uint32_t i = 0; i < BTF_INFO_VLEN(t->info); ++i)
			if (!strcmp(btf__name_by_offset(btf, m[i].name_off),
				    name)) {
				if (to != nullptr)
					*to = btf__resolve_type(btf, m[i].type);
				return m[i].offset / 8;
			}
		return -1;
	};
	const struct {
		const char *name;
		long off;
	} flat[] = { { "pid", offsetof(task, pid) },
		     { "tgid", offsetof(task, tgid) },
		     { "__state", offsetof(task, state) },
		     { "nvcsw", offsetof(task, nvcsw) },
		     { "nivcsw", offsetof(task, nivcsw) },
		     { "comm", offsetof(task, comm) } };
	for (const auto &f : flat)
		REQUIRE(member(tid, f.name) == f.off);
	int ct = 0, st = 0, tt = 0;
	(void)member(tid, "comm", &ct);
	REQUIRE(btf__resolve_size(btf, ct) == (int)sizeof(task::comm));
	REQUIRE(member(tid, "se", &st) == offsetof(task, sum_exec_runtime));
	REQUIRE(member(st, "sum_exec_runtime") == 0);
	REQUIRE(member(tid, "thread", &tt) == offsetof(task, tpbase));
#if defined(__x86_64__)
	REQUIRE(member(tt, "fsbase") == 0);
#else
	REQUIRE(member(tt, "uw", &ct) == 0);
	REQUIRE(member(ct, "tp_value") == 0);
#endif
	REQUIRE(btf__find_by_name_kind(btf, "bpf_iter__task", BTF_KIND_STRUCT) >
		0);
	btf__free(btf);
}

TEST_CASE("vmlinux BTF passes through when readable, synthetic only when absent",
	  "[syscall-server][mock-file][synthetic-fs]")
{
	unsetenv("BPFTIME_BTF_PATH");
	// The server's pass-through-vs-synthetic choice is the exact same
	// resolved decision the runtime writes its task bytes against.
	const bool use_host =
		bpftime::bpftime_resolve_current_task_btf_layout().use_host_btf;
	auto resolved =
		bpftime::resolve_redirected_path("/sys/kernel/btf/vmlinux");
	if (access("/sys/kernel/btf/vmlinux", R_OK) == 0) {
		REQUIRE(use_host);
		REQUIRE_FALSE(resolved.has_value());
	} else {
		REQUIRE_FALSE(use_host);
		REQUIRE(resolved.has_value());
		struct btf *btf = btf__parse_raw(resolved->c_str());
		REQUIRE(libbpf_get_error(btf) == 0);
		REQUIRE(btf__find_by_name_kind(btf, "task_struct",
					       BTF_KIND_STRUCT) > 0);
		btf__free(btf);
	}
}

TEST_CASE("Concurrent BTF layout child", "[.][btf_layout_race_child]")
{
	if (getenv("BPFTIME_TEST_BTF_LAYOUT_RACE_CHILD") == nullptr)
		return;
	// This runs in a fresh execve'd image, so the process-wide layout is
	// still uninitialized and every parked thread enters the first
	// resolution simultaneously. One thread publishes the layout while the
	// rest observe the in-flight state; every thread must read the identical
	// offsets instead of a transient synthetic layout that later task writes
	// would disagree with.
	constexpr int thread_count = 32;
	struct observed_layout {
		bool use_host_btf;
		uint32_t pid_off, tgid_off, tpbase_off;
	};
	std::vector<observed_layout> observed(thread_count);
	std::atomic<int> parked{ 0 };
	std::atomic<bool> start{ false };
	std::vector<std::thread> workers;
	workers.reserve(thread_count);
	for (int i = 0; i < thread_count; i++) {
		workers.emplace_back([&, i]() {
			parked.fetch_add(1, std::memory_order_release);
			while (!start.load(std::memory_order_acquire))
				std::this_thread::yield();
			const auto &layout =
				bpftime::bpftime_resolve_current_task_btf_layout();
			observed[i] = { layout.use_host_btf, layout.pid_off,
					layout.tgid_off, layout.tpbase_off };
		});
	}
	while (parked.load(std::memory_order_acquire) != thread_count)
		std::this_thread::yield();
	start.store(true, std::memory_order_release);
	for (auto &worker : workers)
		worker.join();
	const auto &stable =
		bpftime::bpftime_resolve_current_task_btf_layout();
	for (const auto &layout : observed) {
		REQUIRE(layout.use_host_btf == stable.use_host_btf);
		REQUIRE(layout.pid_off == stable.pid_off);
		REQUIRE(layout.tgid_off == stable.tgid_off);
		REQUIRE(layout.tpbase_off == stable.tpbase_off);
	}
}

TEST_CASE("Concurrent first callers share one current-task BTF layout",
	  "[syscall-server][mock-file][synthetic-fs]")
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (pid == 0) {
		setenv("BPFTIME_TEST_BTF_LAYOUT_RACE_CHILD", "1", 1);
		execl("/proc/self/exe", "bpftime_runtime_tests",
		      "[btf_layout_race_child]", (char *)nullptr);
		_exit(127);
	}
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}
#endif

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
	char buffer[512] = {};
	size_t total = 0;
	for (;;) {
		ssize_t n = read(pipefd[0], buffer + total,
				 sizeof(buffer) - 1 - total);
		if (n <= 0)
			break;
		total += static_cast<size_t>(n);
	}
	close(pipefd[0]);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
	REQUIRE(total > 0);
	std::error_code ec;
	REQUIRE_FALSE(
		std::filesystem::exists(std::filesystem::path(buffer), ec));
}

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("uprobe proc fd paths retain their backing file after close",
          "[syscall-server][uprobe][proc-fd]")
{
	shm_fixture fixture;
	syscall_context ctx;
	int source_fd = open("/proc/self/exe", O_RDONLY | O_CLOEXEC);
	REQUIRE(source_fd >= 0);
	BOOST_SCOPE_EXIT_ALL(&) { if (source_fd >= 0) close(source_fd); };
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
	const auto *manager = bpftime::shm_holder.global_shared_memory.get_manager();
	REQUIRE(manager != nullptr);
	const auto &perf = std::get<bpftime::bpf_perf_event_handler>(
		manager->get_handler(id));
	const auto &uprobe = std::get<bpftime::uprobe_perf_event_data>(perf.data);
	REQUIRE(std::string(uprobe._module_name) == backing);
	REQUIRE(uprobe.pid == getpid());
	REQUIRE(uprobe.offset == attr.config2);
}
#endif

TEST_CASE("uprobe map_files EPERM fallback stores logical backing path",
	  "[rootless][map_files][uprobe]")
{
	char tmp_path[] = "/tmp/bpftime-uprobe-mf.XXXXXX";
	int tmp_fd = mkstemp(tmp_path);
	REQUIRE(tmp_fd >= 0);
	BOOST_SCOPE_EXIT_ALL(&)
	{
		close(tmp_fd);
		unlink(tmp_path);
	};
	REQUIRE(ftruncate(tmp_fd, 4096) == 0);
	void *mapping =
		mmap(nullptr, 4096, PROT_READ, MAP_PRIVATE, tmp_fd, 0);
	REQUIRE(mapping != MAP_FAILED);
	BOOST_SCOPE_EXIT_ALL(&) { munmap(mapping, 4096); };

	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		close(pipefd[0]);
		{
			shm_fixture child_shm;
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
			const auto *mgr = bpftime::shm_holder
						  .global_shared_memory
						  .get_manager();
			if (!mgr || !mgr->is_allocated(id))
				_exit(4);
			const auto &perf =
				std::get<bpftime::bpf_perf_event_handler>(
					mgr->get_handler(id));
			const auto &uprobe =
				std::get<bpftime::uprobe_perf_event_data>(
					perf.data);
			const char *mod = uprobe._module_name;
			(void)write(pipefd[1], mod, strlen(mod));
		}
		close(pipefd[1]);
		_exit(0);
	}
	close(pipefd[1]);
	char resolved[512] = {};
	size_t total = 0;
	for (;;) {
		ssize_t n = read(pipefd[0], resolved + total,
				 sizeof(resolved) - 1 - total);
		if (n <= 0)
			break;
		total += (size_t)n;
	}
	close(pipefd[0]);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
	REQUIRE(std::string(resolved, total) == tmp_path);
}

TEST_CASE("unavailable tracefs probe event lists are readable empty snapshots",
	  "[syscall-server][tracefs-event-lists]")
{
	const char *path = GENERATE(
		"/sys/kernel/tracing/kprobe_events",
		"/sys/kernel/tracing/uprobe_events",
		"/sys/kernel/debug/tracing/kprobe_events",
		"/sys/kernel/debug/tracing/uprobe_events");
	shm_fixture fixture;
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
