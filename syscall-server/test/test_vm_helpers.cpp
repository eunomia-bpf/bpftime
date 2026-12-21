// SPDX-License-Identifier: MIT
// Integration boundaries that require the linked runtime test executable.
#include <ebpf-vm.h>
#include "program.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <cerrno>
#include <cstring>
#include <thread>
#include <unistd.h>
#ifdef __linux__
#include "syscall_trace_attach_impl.hpp"
#include "syscall_trace_attach_private_data.hpp"
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <filesystem>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#endif

using namespace bpftime;
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
static constexpr ebpf_inst done{ .code = EBPF_OP_EXIT };
static ebpf_inst call(int id)
{
	return { .code = EBPF_OP_CALL, .imm = id };
}

TEST_CASE("Device helpers bypass host registration", "[helper][load]")
{
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	const ebpf_inst code[] = { { .code = 0xb7 }, call(503), done };
	bpftime_prog prog(code, 3, "cuda__unreg_helper", test_config());
	REQUIRE(prog.get_insns()[1].imm == 503);
	REQUIRE(prog.bpftime_prog_load(false) == 0);
#else
	const ebpf_inst code[] = { { .code = 0xb7 }, call(506), done };
	bpftime_prog prog(code, 3, "t_helper__rocm", test_config());
	REQUIRE(prog.is_rocm());
	const bool jit = GENERATE(false, true);
	REQUIRE(prog.bpftime_prog_load(jit) == 0);
	REQUIRE(prog.prepare_for_signal_execution() == -ENOTSUP);
	uint64_t ret = 0;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &ret) == -EINVAL);
#endif
}
#endif
#ifdef __linux__
#ifdef ENABLE_PROBE_READ_CHECK
#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("Native callback scopes advance the probe snapshot")
{
	alignas(16) uint64_t src = 1, dst = 0;
	for (uint64_t expected : { 1, 2 }) {
		attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		REQUIRE(bpftime_probe_read(uintptr_t(&dst), 8, uintptr_t(&src),
					   0, 0) == 0);
		REQUIRE(dst == expected);
		++src;
	}
}
#endif
static int64_t successful_syscall(int64_t, int64_t, int64_t, int64_t, int64_t,
				  int64_t, int64_t, int64_t, int64_t, int64_t)
{
	return 0; // the host syscall succeeds, so libc never rewrites errno
}

TEST_CASE("Faulting probe read in a syscall trace callback keeps host errno")
{
	bpftime::attach::syscall_trace_attach_impl attacher;
	attacher.set_original_syscall_function(successful_syscall);
	int64_t read_ret = 0;
	for (bool is_enter : { true, false }) {
		bpftime::attach::syscall_trace_attach_private_data data;
		data.sys_nr = SYS_getpid;
		data.is_enter = is_enter;
		REQUIRE(attacher.create_attach_with_ebpf_callback(
				[&](const void *, size_t, uint64_t *) -> int {
					uint64_t dst = 0;
					read_ret = bpftime_probe_read(
						(uint64_t)&dst, sizeof(dst), 1,
						0, 0);
					return 0;
				},
				data,
				bpftime::attach::ATTACH_SYSCALL_TRACE) >= 0);
	}
	errno = 12345;
	REQUIRE(attacher.dispatch_syscall(SYS_getpid, 0, 0, 0, 0, 0, 0) == 0);
	const int host_errno = errno;
	REQUIRE(read_ret == -EFAULT);
	REQUIRE(host_errno == 12345);
}
#endif

static bool task_test_no_btf = false;
extern "C" struct btf *__real_btf__parse_raw(const char *);
extern "C" struct btf *__wrap_btf__parse_raw(const char *path)
{
	return task_test_no_btf ? nullptr : __real_btf__parse_raw(path);
}

static int child_status(auto run)
{
	pid_t pid = fork();
	REQUIRE(pid >= 0);
	if (!pid)
		_exit(run());
	int status = 0;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(WIFEXITED(status));
	return WEXITSTATUS(status);
}

#if defined(__x86_64__) || defined(__aarch64__)
static auto task()
{
	return reinterpret_cast<uint8_t *>(
		bpftime_get_current_task(0, 0, 0, 0, 0));
}

TEST_CASE("Task storage and thread pointer with and without host BTF",
	  "[task-layout]")
{
	// Registration caches the layout, so start a fresh image for each
	// variant.
	auto mode = getenv("BPFTIME_TEST_LAYOUT");
	if (!mode) {
		const char *variant = GENERATE("host", "fallback");
		REQUIRE(child_status([&] {
				setenv("BPFTIME_TEST_LAYOUT", variant, 1);
				execl("/proc/self/exe", "runtime-tests",
				      "[task-layout]", nullptr);
				return 1;
			}) == 0);
		return;
	}
	task_test_no_btf = strcmp(mode, "fallback") == 0;
	size_t size = 65536;
	auto *btf = __wrap_btf__parse_raw("/sys/kernel/btf/vmlinux");
	if (btf && !libbpf_get_error(btf)) {
		int id = btf__find_by_name_kind(btf, "task_struct",
						BTF_KIND_STRUCT);
		auto n = id > 0 ? btf__resolve_size(btf, id) : -1;
		if (n > 0)
			size = n;
		btf__free(btf);
	}
	REQUIRE(size > sizeof(void *));
	REQUIRE(size <= 65536);
	const size_t offset = size - sizeof(void *);
	unsetenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET");
	bpftime_rs_bootstrap_config(const_cast<BootstrapConfig *>(agent_config()));
	auto slot = bpftime_get_current_task_tpbase_offset();
	auto *base = task();
	REQUIRE(base);
	auto matches = [](uint8_t *p, size_t off) {
		void *tp = nullptr;
		if (p)
			memcpy(&tp, p + off, sizeof(tp));
		return tp == __builtin_thread_pointer();
	};
	int count = 0;
	for (size_t i = 0; i < 65536; i += sizeof(void *))
		if (matches(base, i)) {
			REQUIRE(i == size_t(slot));
			++count;
		}
	REQUIRE(count == 1);
	REQUIRE(child_status([&] {
			setenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET",
			       std::to_string(offset).c_str(), 1);
			bpftime_rs_bootstrap_config(const_cast<BootstrapConfig *>(agent_config()));
			auto *p = task();
			if (!p || uintptr_t(p) % 64 || p[offset - 1] ||
			    !matches(p, offset) || task() != p)
				return 1;
			bool ok = false;
			std::thread([&] {
				auto *other = task();
				ok = other != p && matches(other, offset);
			}).join();
			return ok ? 0 : 2;
		}) == 0);
}

TEST_CASE("Host BTF task identity follows threads and fork", "[task-identity]")
{
	auto *btf = __real_btf__parse_raw("/sys/kernel/btf/vmlinux");
	if (!btf || libbpf_get_error(btf))
		SKIP("Host BTF unavailable");
	int id = btf__find_by_name_kind(btf, "task_struct", BTF_KIND_STRUCT);
	REQUIRE(id > 0);
	auto *type = btf__type_by_id(btf, id);
	auto offset = [&](const char *name) {
		auto *m = btf_members(type);
		for (unsigned i = 0; i < btf_vlen(type); i++)
			if (!strcmp(btf__name_by_offset(btf, m[i].name_off),
				    name) &&
			    btf__resolve_size(btf, m[i].type) == 4)
				return int(m[i].offset / 8);
		return -1;
	};
	int tid = offset("pid"), tgid = offset("tgid");
	btf__free(btf);
	REQUIRE(tid >= 0);
	REQUIRE(tgid >= 0);
	bpftime_get_current_task_tpbase_offset();
	auto identity = [] {
		return bpftime_get_current_pid_tgid(0, 0, 0, 0, 0);
	};
	auto from_task = [&] {
		uint32_t lo = 0, hi = 0;
		if (auto *p = task()) {
			memcpy(&lo, p + tid, 4);
			memcpy(&hi, p + tgid, 4);
		}
		return (uint64_t(hi) << 32) | lo;
	};
	auto parent = identity();
	REQUIRE(from_task() == parent);
	uint64_t worker = 0, actual = 0;
	std::thread([&] {
		worker = from_task();
		actual = identity();
	}).join();
	REQUIRE(worker == actual);
	REQUIRE(uint32_t(worker) != uint32_t(parent));
	REQUIRE((worker >> 32) == (parent >> 32));
	REQUIRE(child_status([&] {
			return from_task() != identity() ||
			       (from_task() >> 32) == (parent >> 32);
		}) == 0);
}
#endif
static thread_local bool tracking;
static thread_local unsigned allocations;
extern "C" {
void *__real_malloc(size_t) noexcept;
void *__real_calloc(size_t, size_t) noexcept;
void *__real_realloc(void *, size_t) noexcept;
void *__wrap_malloc(size_t n) noexcept
{
	if (tracking)
		++allocations;
	return __real_malloc(n);
}
void *__wrap_calloc(size_t n, size_t size) noexcept
{
	if (tracking)
		++allocations;
	return __real_calloc(n, size);
}
void *__wrap_realloc(void *p, size_t n) noexcept
{
	if (tracking)
		++allocations;
	return __real_realloc(p, n);
}
}

TEST_CASE("First comm after exec observes the new basename without allocating",
	  "[comm][reentry]")
{
	namespace fs = std::filesystem;
	constexpr char name[] =
		"bpftime-runtime-comm-reentry-probe-0123456789abcdef";
	char buf[256];
	auto read = [&] {
		return bpftime_get_current_comm(uintptr_t(buf), sizeof(buf), 0,
						0, 0);
	};
	if (getenv("BPFTIME_TEST_COMM_REENTRY")) {
		tracking = true;
		auto rc = read();
		tracking = false;
		REQUIRE(rc == 0);
		REQUIRE(allocations == 0);
		REQUIRE(strcmp(buf, name) == 0);
		return;
	}
	REQUIRE(read() == 0);
	const std::string parent = buf;
	char dir[] = "/tmp/bpftime-comm-XXXXXX";
	REQUIRE(mkdtemp(dir));
	auto path = fs::path(dir) / name;
	auto self = fs::read_symlink("/proc/self/exe");
	if (link(self.c_str(), path.c_str())) {
		REQUIRE((errno == EXDEV || errno == EPERM));
		REQUIRE(fs::copy_file(self, path));
	}
	auto rc = child_status([&] {
		if (read() || parent != buf)
			return 1;
		setenv("BPFTIME_TEST_COMM_REENTRY", "1", 1);
		execl(path.c_str(), path.c_str(), "[comm][reentry]", nullptr);
		return 2;
	});
	fs::remove(path);
	fs::remove(dir);
	REQUIRE(rc == 0);
}

static uint64_t expected_pid;
static void small_stack()
{
	char buf[16];
	for (int i = 0; i < 2; i++) {
		if (expected_pid ?
			    bpftime_get_current_pid_tgid(0, 0, 0, 0, 0) !=
				    expected_pid :
			    bpftime_get_current_comm(uintptr_t(buf),
						     sizeof(buf), 0, 0, 0) != 0)
			_exit(1);
	}
	_exit(0);
}

TEST_CASE("Cold and cached helpers fit a guarded 4 KiB stack",
	  "[comm-small-stack][pid-small-stack]")
{
	bool pid = GENERATE(false, true);
	int rc = child_status([&] {
		rlimit cores{};
		setrlimit(RLIMIT_CORE, &cores);
		unsetenv("BPFTIME_HOST_PROCFS");
		bpftime_rs_bootstrap_config(const_cast<BootstrapConfig *>(agent_config()));
		if (pid)
			expected_pid = (uint64_t(getpid()) << 32) |
				       syscall(SYS_gettid);
		size_t page = getpagesize();
		auto *p = static_cast<char *>(mmap(nullptr, 3 * page, PROT_NONE,
						   MAP_PRIVATE | MAP_ANONYMOUS,
						   -1, 0));
		ucontext_t small{};
		if (p == MAP_FAILED ||
		    mprotect(p + page, page, PROT_READ | PROT_WRITE) ||
		    getcontext(&small))
			return 77;
		small.uc_stack.ss_sp = p + page;
		small.uc_stack.ss_size = 4096;
		makecontext(&small, small_stack, 0);
		setcontext(&small);
		return 77;
	});
	if (rc == 77)
		SKIP("Guarded stack unavailable");
	REQUIRE(rc == 0);
}
#endif
