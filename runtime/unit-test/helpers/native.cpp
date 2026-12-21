// SPDX-License-Identifier: MIT
// Integration boundaries that require the linked runtime test executable.
#include "bpftime_helper_group.hpp"
#include "bpftime_logger.hpp"
#include "unit-test/common_def.hpp"
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <ctime>
#include <thread>
#include <unistd.h>
#ifdef __linux__
#include "syscall_trace_attach_impl.hpp"
#include "syscall_trace_attach_private_data.hpp"
#include "syscall-server/filter.h"
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <barrier>
#include <filesystem>
#include <fstream>
#include <sched.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <linux/seccomp.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <ucontext.h>
#endif

using namespace bpftime;
static constexpr auto helpers =
	bpftime_helper_group::get_kernel_utils_helper_group();
static constexpr ebpf_inst done{ .code = EBPF_OP_EXIT };
static ebpf_inst call(int id)
{
	return { .code = EBPF_OP_CALL, .imm = id };
}

static void load(bpftime_prog &prog, bool jit = false)
{
	REQUIRE(helpers.add_helper_group_to_prog(&prog) == 0);
	REQUIRE(prog.bpftime_prog_load(jit) == 0);
}
static uint64_t execute(bpftime_prog &prog, void *ctx = nullptr)
{
	uint64_t ret = 0;
	REQUIRE(prog.bpftime_prog_exec(ctx, ctx ? 8 : 0, &ret) == 0);
	return ret;
}

TEST_CASE("Helper registration and load admission", "[helper][load]")
{
	const auto ids = helpers.get_helper_ids();
	for (int id : { 35, 127, 158, 134 })
		REQUIRE(std::count(ids.begin(), ids.end(), id) == 1);
	REQUIRE(int64_t(bpftime_seq_write(0, 0, 0)) == -EOPNOTSUPP);
	const int id = GENERATE(109, 7);
	const ebpf_inst code[] = { { .code = 0xb7 }, call(id), done };
	bpftime_prog prog(code, 3, "admission", {});
	REQUIRE(prog.get_insns()[1].imm == id);
	if (id == 7)
		load(prog);
	else
		REQUIRE(prog.bpftime_prog_load(false) < 0);
}
#if defined(BPFTIME_ENABLE_CUDA_ATTACH) || defined(BPFTIME_ENABLE_ROCM_ATTACH)
TEST_CASE("Device helpers bypass host registration", "[helper][load]")
{
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
	const ebpf_inst code[] = { { .code = 0xb7 }, call(503), done };
	bpftime_prog prog(code, 3, "cuda__unreg_helper", {});
	REQUIRE(prog.get_insns()[1].imm == 503);
	REQUIRE(prog.bpftime_prog_load(false) == 0);
#else
	const ebpf_inst code[] = { { .code = 0xb7 }, call(506), done };
	bpftime_prog prog(code, 3, "t_helper__rocm", {});
	REQUIRE(prog.is_rocm());
	const bool jit = GENERATE(false, true);
	REQUIRE(prog.bpftime_prog_load(jit) == 0);
	REQUIRE(prog.prepare_for_signal_execution() == -ENOTSUP);
	uint64_t ret = 0;
	REQUIRE(prog.bpftime_prog_exec(nullptr, 0, &ret) == -EINVAL);
#endif
}
#endif

TEST_CASE("CO-RE poison is neutralized before backend load", "[helper][load]")
{
	const ebpf_inst code[] = {
		{ .code = 0xb7, .dst_reg = 1 },
		{ .code = EBPF_OP_JEQ_IMM, .dst_reg = 1, .off = 1 },
		call(0xbad2310),
		{ .code = 0xb7, .imm = 42 },
		done
	};
	// The constructor must leave LDDW payloads and local calls intact.
	const ebpf_inst local[] = {
		{ .code = EBPF_OP_LDDW,
		  .dst_reg = 2,
		  .imm = int32_t(0xcafebabe) },
		{ .imm = int32_t(0xdeadbeef) },
		{ .code = EBPF_OP_CALL, .src_reg = 2, .imm = 0xbad2310 },
		done
	};
	const char *backends[] = { "ubpf",
#ifdef BPFTIME_LLVM_JIT
				   "llvm"
#endif
	};
	for (auto vm : backends)
		for (bool jit : { false, true }) {
			CAPTURE(vm, jit);
			runtime_config config;
			config.set_vm_name(vm);
			bpftime_prog unchanged(local, 4, "local", config);
			REQUIRE(memcmp(unchanged.get_insns().data(), local,
				       sizeof(local)) == 0);
			bpftime_prog prog(code, 5, "t_core_poison", config);
			REQUIRE(prog.get_insns()[2].code == EBPF_OP_EXIT);
			REQUIRE(prog.bpftime_prog_load(jit) == 0);
			REQUIRE(execute(prog) == 42);
		}
#if defined(BPFTIME_UBPF_JIT) || defined(BPFTIME_LLVM_JIT)
	bpftime_prog trap(code, 5, "t_core_poison_trap", {});
	REQUIRE(trap.bpftime_prog_load(true) == 0);
	REQUIRE(trap.prepare_for_signal_execution() == 0);
#endif
}

// Load pointers through real LDDW pairs, including their high halves.
static uint64_t run(int helper, std::initializer_list<uintptr_t> args)
{
	REQUIRE(args.size() <= 5);
	ebpf_inst code[12]{};
	int n = 0, reg = 0;
	for (auto value : args) {
		auto &i = code[n++];
		i.dst_reg = ++reg;
		i.imm = int32_t(value);
		if (value <= INT32_MAX)
			i.code = EBPF_OP_MOV64_IMM;
		else {
			i.code = EBPF_OP_LDDW;
			code[n++].imm = int32_t(value >> 32);
		}
	}
	code[n++] = call(helper);
	code[n++] = done;
	bpftime_prog prog(code, n, "helper_call", {});
	load(prog);
	uint64_t ctx = 0;
	return execute(prog, &ctx);
}
TEST_CASE("String and formatting helpers execute through the VM",
	  "[helpers][trace_printk]")
{
	char buf[64]{};
	auto dst = uintptr_t(buf);
	REQUIRE(run(115, { dst, 8, uintptr_t("text") }) == 5);
	REQUIRE(strcmp(buf, "text") == 0);
	uint64_t args[] = { uint64_t(-7), uintptr_t("comm"), 0xabc, 42, 'z' };
	constexpr char expected[] = "-7 comm abc    42 z";
	REQUIRE(run(165, { dst, sizeof(buf), uintptr_t("%d %s %llx %5u %c"),
			   uintptr_t(args), sizeof(args) }) ==
		sizeof(expected));
	REQUIRE(strcmp(buf, expected) == 0);
	test_global_shm session("bpftime-trace");
	LogRecord records[64];
	bpftime_shm_log_ring_drain(records, 64);
	args[3] = UINT32_MAX;
	constexpr char fmt[] = "%d %s %llx %u %c\n",
		       text[] = "-7 comm abc 4294967295 z\n";
	REQUIRE(run(177, { uintptr_t(fmt), sizeof(fmt), uintptr_t(args),
			   sizeof(args) }) == sizeof(text) - 1);
	std::string out;
	auto n = bpftime_shm_log_ring_drain(records, 64);
	for (size_t i = 0; i < n; i++)
		if (records[i].level < 0)
			out.append(reinterpret_cast<char *>(records[i].data),
				   records[i].len);
	REQUIRE(out == text);
}

TEST_CASE("Clock helpers read the selected host clock", "[helper][load]")
{
	auto [id, clock] = GENERATE(Catch::Generators::table<int, clockid_t>({
#ifdef CLOCK_BOOTTIME
		{ 125, CLOCK_BOOTTIME },
#else
		{ 125, CLOCK_MONOTONIC },
#endif
#ifdef CLOCK_TAI
		{ 208, CLOCK_TAI },
#endif
	}));
	const ebpf_inst code[] = { call(id), done };
	bpftime_prog prog(code, 2, "ktime", {});
	load(prog);
	auto now = [clock = clock] {
		timespec ts{};
		REQUIRE(clock_gettime(clock, &ts) == 0);
		return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
	};
	execute(prog);
	auto before = now(), ret = execute(prog), after = now();
	REQUIRE(ret != 0);
	REQUIRE(before <= ret);
	REQUIRE(ret <= after);
}

TEST_CASE("diagnostics drain as bounded caller-owned records",
	  "[logging][trace_printk]")
{
	test_global_shm session("bpftime-diagnostic");
	LogRecord initial[64];
	bpftime_shm_log_ring_drain(initial, 64);
	LogRecord record;
	const std::string message(sizeof(record.data) + 1, 'x');
	errno = EPERM;
	BPFTIME_LOG_ERROR("{}", message);
	const auto saved = errno;
	REQUIRE(saved == EPERM);
	REQUIRE(bpftime_shm_log_ring_drain(nullptr, 1) == 0);
	REQUIRE(bpftime_shm_log_ring_drain(&record, 0) == 0);
	errno = EPERM;
	auto n = bpftime_shm_log_ring_drain(&record, 1);
	CHECK(errno == EPERM);
	REQUIRE(n == 1);
	REQUIRE(record.level == spdlog::level::err);
	REQUIRE(record.len == sizeof(record.data));
	REQUIRE(memcmp(record.data, message.data(), record.len) == 0);
	REQUIRE(bpftime_shm_log_ring_drain(&record, 1) == 0);
}

#ifdef __linux__
#if defined(__x86_64__)
TEST_CASE("NUMA helper loads and follows the running CPU", "[helper][numa]")
{
	cpu_set_t allowed;
	REQUIRE(sched_getaffinity(0, sizeof(allowed), &allowed) == 0);
	struct restore_affinity {
		cpu_set_t mask;
		~restore_affinity()
		{
			sched_setaffinity(0, sizeof(mask), &mask);
		}
	} restore{ allowed };
	const ebpf_inst insns[] = { call(42), done };
	for (bool jit : { false, true }) {
		bpftime_prog prog(insns, 2, "numa_node", {});
		load(prog, jit);
		for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
			if (!CPU_ISSET(cpu, &allowed))
				continue;
			cpu_set_t pinned;
			CPU_ZERO(&pinned);
			CPU_SET(cpu, &pinned);
			REQUIRE(sched_setaffinity(0, sizeof(pinned), &pinned) ==
				0);
			unsigned expected = 0;
			REQUIRE(syscall(SYS_getcpu, nullptr, &expected,
					nullptr) == 0);
			REQUIRE(execute(prog) == expected);
		}
	}
}
#endif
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
	reload_agent_bootstrap_config_from_env();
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
			reload_agent_bootstrap_config_from_env();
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

// Exercise concurrent execution and fork through the compiled helper call.
TEST_CASE("Compiled cgroup helper across threads and fork",
	  "[cgroup][cgroup-cold]")
{
	const ebpf_inst code[] = { call(80), done };
	bpftime_prog prog(code, 2, "cgroup", {});
	load(prog, true);
	std::ifstream cg("/proc/self/cgroup");
	std::string line;
	struct stat st {};
	while (std::getline(cg, line))
		if (line.starts_with("0::/"))
			stat(("/sys/fs/cgroup" + line.substr(3)).c_str(), &st);
	std::barrier start(16);
	std::thread workers[16];
	bool results[16]{};
	for (int i = 0; i < 16; i++)
		workers[i] = std::thread([&, i] {
			start.arrive_and_wait();
			uint64_t v = UINT64_MAX;
			results[i] =
				prog.bpftime_prog_exec(nullptr, 0, &v) == 0 &&
				v == st.st_ino;
		});
	for (auto &t : workers)
		t.join();
	for (bool ok : results)
		REQUIRE(ok);
	REQUIRE(execute(prog) == st.st_ino);
	if (!st.st_ino)
		SKIP("Positive cgroup v2 ID unavailable");
	auto deny = [] {
		sock_filter filter[] = {
			BPF_STMT(BPF_LD | BPF_W | BPF_ABS, 0),
			BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_openat, 3, 0),
			BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_read, 2, 0),
			BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_newfstatat, 1,
				 0),
			BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
			BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES)
		};
		sock_fprog p{ 6, filter };
		return !prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) &&
		       !prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &p);
	};
	auto matches = [&](uint64_t expected) {
		uint64_t out = UINT64_MAX;
		return !prog.bpftime_prog_exec(nullptr, 0, &out) &&
		       out == expected;
	};
	bool warm = false;
	std::thread([&] {
		warm = deny();
		for (int i = 0; warm && i < 100; i++)
			warm = matches(st.st_ino);
	}).join();
	REQUIRE(warm);
	REQUIRE(child_status([&] { return !deny() || !matches(0); }) == 0);
	REQUIRE(execute(prog) == st.st_ino);
}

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
		reload_agent_bootstrap_config_from_env();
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
