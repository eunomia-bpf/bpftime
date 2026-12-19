#include "bpftime_helper_group.hpp"
#include "bpftime_config.hpp"
#include "bpftime_thread_ctx.hpp"
#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "syscall_server_utils.hpp"
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <limits.h>
#endif
#include "base_attach_impl.hpp"
#include "syscall_trace_attach_impl.hpp"
#include "syscall_trace_attach_private_data.hpp"
#include <algorithm>
#include <catch2/catch_test_macros.hpp>
#include <spdlog/spdlog.h>
#include <cerrno>
#include <cstddef>
#include <cstring>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <thread>
#include <atomic>
#include <vector>
#include <unistd.h>
#include <signal.h>

static volatile sig_atomic_t forwarded_sigsegv = 0;

static void count_sigsegv(int)
{
	forwarded_sigsegv = forwarded_sigsegv + 1;
}

static void count_replaced_sigsegv(int)
{
	forwarded_sigsegv = forwarded_sigsegv + 2;
}

extern "C" {

int64_t bpftime_probe_read(uint64_t dst, int64_t size, uint64_t ptr, uint64_t,
			   uint64_t);
int64_t bpftime_probe_write_user(uint64_t dst, uint64_t src, int64_t len,
				 uint64_t, uint64_t);
int64_t bpf_probe_read_str(uint64_t dst, uint64_t size, uint64_t src, uint64_t,
			   uint64_t);
}

TEST_CASE("Test bpftime_probe_read") // test for bpftime_probe_read
{
	int dst[4] = { 0 };
	int src[4] = { 1, 2, 3, 4 };
	uint64_t size = sizeof(src);
	int64_t ret =
		bpftime_probe_read((uint64_t)dst, size, (uint64_t)src, 0, 0);
	REQUIRE(ret == 0);
	size_t len = sizeof(src) / sizeof(src[0]);
	for (size_t i = 0; i < len; i++) {
		REQUIRE(dst[i] == src[i]);
	}
#ifdef ENABLE_PROBE_READ_CHECK
	ret = bpftime_probe_read((uint64_t)dst, size, (uint64_t)(nullptr), 0,
				 0);
	REQUIRE(ret == -EFAULT);

	ret = bpftime_probe_read((uint64_t)(nullptr), size, (uint64_t)(nullptr),
				 0, 0);
	REQUIRE(ret == -EFAULT);
#endif
}

#ifdef ENABLE_PROBE_READ_CHECK
static int64_t successful_syscall(int64_t, int64_t, int64_t, int64_t, int64_t,
				  int64_t, int64_t, int64_t, int64_t, int64_t)
{
	return 0; // the host syscall succeeds, so libc never rewrites errno
}

// A faulting probe read inside a syscall-trace callback goes through libc's
// syscall(SYS_process_vm_readv) wrapper, which sets errno (#1407).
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
				data, bpftime::attach::ATTACH_SYSCALL_TRACE) >=
			0);
	}
	errno = 12345;
	REQUIRE(attacher.dispatch_syscall(SYS_getpid, 0, 0, 0, 0, 0, 0) == 0);
	const int host_errno = errno;
	REQUIRE(read_ret == -EFAULT);
	REQUIRE(host_errno == 12345);
}
#endif

TEST_CASE("Test repeated valid probe memory access")
{
	int src[4] = { 1, 2, 3, 4 };
	int read_dst[4] = { 0 };
	int write_dst[4] = { 0 };
	uint64_t size = sizeof(src);

	for (size_t i = 0; i < 4; i++) {
		std::memset(read_dst, 0, sizeof(read_dst));
		std::memset(write_dst, 0, sizeof(write_dst));
		REQUIRE(bpftime_probe_read((uint64_t)read_dst, size,
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(std::memcmp(read_dst, src, size) == 0);
		REQUIRE(bpftime_probe_write_user((uint64_t)write_dst,
						 (uint64_t)src, size, 0,
						 0) == 0);
		REQUIRE(std::memcmp(write_dst, src, size) == 0);
	}
}

TEST_CASE("Test bpf_probe_read_str")
{
	char destination[8] = {};
	const char source[] = "text";

	REQUIRE(bpf_probe_read_str((uint64_t)destination, sizeof(destination),
				   (uint64_t)source, 0, 0) == sizeof(source));
	REQUIRE(std::strcmp(destination, source) == 0);

	std::memset(destination, 'x', sizeof(destination));
	REQUIRE(bpf_probe_read_str((uint64_t)destination, 3, (uint64_t)source,
				   0, 0) == 3);
	REQUIRE(std::strcmp(destination, "te") == 0);
	REQUIRE(bpf_probe_read_str((uint64_t)destination, 0, (uint64_t)source,
				   0, 0) == 0);
#ifdef ENABLE_PROBE_READ_CHECK
	std::memset(destination, 'x', sizeof(destination));
	REQUIRE(bpf_probe_read_str((uint64_t)destination, sizeof(destination),
				   0, 0, 0) == -EFAULT);
	REQUIRE(destination[0] == '\0');
	REQUIRE(bpf_probe_read_str(0, sizeof(destination), (uint64_t)source, 0,
				   0) == -EFAULT);

	long page_size = sysconf(_SC_PAGESIZE);
	REQUIRE(page_size > 0);
	auto pages = (char *)mmap(nullptr, (size_t)page_size * 2,
				  PROT_READ | PROT_WRITE,
				  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
	REQUIRE(pages != MAP_FAILED);
	pages[page_size - 2] = 'a';
	pages[page_size - 1] = '\0';
	REQUIRE(mprotect(pages + page_size, (size_t)page_size, PROT_NONE) == 0);
	REQUIRE(bpf_probe_read_str((uint64_t)destination, sizeof(destination),
				   (uint64_t)(pages + page_size - 2), 0,
				   0) == 2);
	REQUIRE(std::strcmp(destination, "a") == 0);

	pages[page_size - 1] = 'b';
	std::memset(destination, 'x', sizeof(destination));
	REQUIRE(bpf_probe_read_str((uint64_t)destination, sizeof(destination),
				   (uint64_t)(pages + page_size - 2), 0,
				   0) == -EFAULT);
	for (char value : destination)
		REQUIRE(value == '\0');
	REQUIRE(munmap(pages, (size_t)page_size * 2) == 0);
#endif
}

TEST_CASE("Test probe access preserves application SIGSEGV handlers")
{
	int parent_src = 1;
	int parent_dst = 0;
	REQUIRE(bpftime_probe_read((uint64_t)&parent_dst, sizeof(parent_dst),
				   (uint64_t)&parent_src, 0, 0) == 0);

	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		struct rlimit no_core = { 0, 0 };
		struct sigaction application_handler = {};
		setrlimit(RLIMIT_CORE, &no_core);
		application_handler.sa_handler = count_sigsegv;
		sigemptyset(&application_handler.sa_mask);
		if (sigaction(SIGSEGV, &application_handler, nullptr) != 0)
			_exit(2);

		int src = 1;
		int dst = 0;
		if (bpftime_probe_read((uint64_t)&dst, sizeof(dst),
				       (uint64_t)&src, 0, 0) != 0 ||
		    dst != src)
			_exit(3);
		int raise_result = -1;
		std::thread worker(
			[&raise_result]() { raise_result = raise(SIGSEGV); });
		worker.join();
		if (raise_result != 0 || forwarded_sigsegv != 1)
			_exit(4);

		application_handler.sa_handler = count_replaced_sigsegv;
		if (sigaction(SIGSEGV, &application_handler, nullptr) != 0)
			_exit(5);
		if (bpftime_probe_read((uint64_t)&dst, sizeof(dst),
				       (uint64_t)&src, 0, 0) != 0)
			_exit(6);

		raise_result = raise(SIGSEGV);
		_exit(raise_result == 0 && forwarded_sigsegv == 3 ? 0 : 7);
	}

	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("Test bpftime_probe_write_user") // test for bpftime_probe_write_user
{
	int dst[4] = { 0 };
	int src[4] = { 1, 2, 3, 4 };
	uint64_t size = sizeof(src);
	int64_t ret = bpftime_probe_write_user((uint64_t)dst, (uint64_t)src,
					       size, 0, 0);
	REQUIRE(ret == 0);
	size_t len = 4;
	for (size_t i = 0; i < len; i++) {
		REQUIRE(dst[i] == src[i]);
	}

#ifdef ENABLE_PROBE_WRITE_CHECK

	ret = bpftime_probe_write_user((uint64_t)(nullptr), (uint64_t)(src),
				       size, 0, 0);
	REQUIRE(ret == -EFAULT);

	ret = bpftime_probe_write_user((uint64_t)dst, (uint64_t)(nullptr), size,
				       0, 0);
	REQUIRE(ret == -EFAULT);

#endif

	void *dst1 = (void *)(dst);
	void *src1 = (void *)(src);
	ret = bpftime_probe_write_user((uint64_t)dst1, (uint64_t)src1, size, 0,
				       0);
	REQUIRE(ret == 0);
	for (size_t i = 0; i < len; i++) {
		REQUIRE(((int *)dst1)[i] == ((int *)src1)[i]);
	}
}

TEST_CASE("Test Probe read/write size valid or not ")
{
	int dst[4] = { 0 };
	int src[4] = { 1, 2, 3, 4 };
	uint64_t size = sizeof(src);
	int64_t ret =
		bpftime_probe_read((uint64_t)dst, -1, (uint64_t)src, 0, 0);
	REQUIRE(ret == -EFAULT);
	ret = bpftime_probe_write_user((uint64_t)dst, (uint64_t)src, -1, 0, 0);
	REQUIRE(ret == -EFAULT);
	ret = bpftime_probe_read((uint64_t)dst, -1, (uint64_t)(nullptr), 0, 0);
	REQUIRE(ret == -EFAULT);
	ret = bpftime_probe_read((uint64_t)dst, size, (uint64_t)(src), 0, 0);
	REQUIRE(ret == 0);
	for (size_t i = 0; i < 4; i++) {
		REQUIRE(dst[i] == src[i]);
	}
}

TEST_CASE("Test default SIGSEGV handler is preserved")
{
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		struct sigaction default_action = {};
		default_action.sa_handler = SIG_DFL;
		sigemptyset(&default_action.sa_mask);
		if (sigaction(SIGSEGV, &default_action, nullptr) != 0)
			_exit(2);

		int dst = 0;
		int src = 1;
		if (bpftime_probe_read((uint64_t)&dst, sizeof(dst),
				       (uint64_t)&src, 0, 0) != 0)
			_exit(3);

		struct sigaction current_action = {};
		if (sigaction(SIGSEGV, nullptr, &current_action) != 0)
			_exit(4);
		_exit(current_action.sa_handler == SIG_DFL ? 0 : 5);
	}

	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

extern "C" uint64_t bpftime_get_current_task(uint64_t, uint64_t, uint64_t,
					     uint64_t, uint64_t);
extern "C" long bpftime_get_current_task_tpbase_offset() noexcept;
extern "C" uint64_t bpftime_seq_write(uint64_t, uint64_t, uint64_t);

TEST_CASE("Task and seq_write helpers are registered")
{
	auto ids =
		bpftime::bpftime_helper_group::get_kernel_utils_helper_group()
			.get_helper_ids();
	for (int id : { 35, 127, 158 })
		REQUIRE(std::find(ids.begin(), ids.end(), id) != ids.end());
	REQUIRE(static_cast<int64_t>(bpftime_seq_write(0, 0, 0)) ==
		-EOPNOTSUPP);
}

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
namespace
{
// Parse the pid/tgid byte offsets of task_struct from the BTF a BPF client
// actually loads: the host vmlinux when it is passed through, or the
// syscall server's materialized synthetic fallback. It reads only the
// advertised BTF bytes, never the runtime's resolved offsets.
bool parse_task_offsets(const struct btf *btf, long &pid_off,
				long &tgid_off) noexcept
{
	bool ok = false;
	for (__u32 id = 1; id < btf__type_cnt(btf); id++) {
		const struct btf_type *type = btf__type_by_id(btf, id);
		if (type == nullptr ||
		    BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT ||
		    BTF_INFO_VLEN(type->info) == 0)
			continue;
		const char *name = btf__name_by_offset(btf, type->name_off);
		if (name == nullptr || strcmp(name, "task_struct") != 0)
			continue;
		const auto *member =
			reinterpret_cast<const struct btf_member *>(type + 1);
		for (uint32_t i = 0; i < BTF_INFO_VLEN(type->info); i++) {
			const char *mname =
				btf__name_by_offset(btf, member[i].name_off);
			if (mname == nullptr)
				continue;
			const long off =
				BTF_MEMBER_BIT_OFFSET(member[i].offset) / 8;
			if (strcmp(mname, "pid") == 0)
				pid_off = off;
			else if (strcmp(mname, "tgid") == 0)
				tgid_off = off;
		}
		ok = pid_off >= 0 && tgid_off >= 0;
		break;
	}
	return ok;
}

// Parse pid/tgid offsets from a BTF blob a BPF client actually loads: the
// host vmlinux when it is passed through, or the materialized synthetic
// fallback. It reads only the advertised BTF bytes, never the runtime's
// resolved offsets.
bool parse_served_task_offsets(const char *btf_path, long &pid_off,
			       long &tgid_off) noexcept
{
	struct btf *btf = btf__parse_raw(btf_path);
	if (btf == nullptr || libbpf_get_error(btf) != 0)
		return false;
	bool ok = parse_task_offsets(btf, pid_off, tgid_off);
	btf__free(btf);
	return ok;
}

// Read the identity bytes bpftime_get_current_task() wrote through the
// advertised offsets and compare them with the live gettid()/getpid(),
// exactly as an external BPF consumer would.
bool task_bytes_match_offsets(long pid_off, long tgid_off) noexcept
{
	auto *task = reinterpret_cast<const uint8_t *>(
		bpftime_get_current_task(0, 0, 0, 0, 0));
	if (task == nullptr)
		return false;
	uint32_t pid = 0, tgid = 0;
	memcpy(&pid, task + pid_off, sizeof(pid));
	memcpy(&tgid, task + tgid_off, sizeof(tgid));
	return pid == static_cast<uint32_t>(syscall(SYS_gettid)) &&
	       tgid == static_cast<uint32_t>(getpid());
}

bool task_bytes_match_served_btf(const char *btf_path) noexcept
{
	long pid_off = -1, tgid_off = -1;
	if (!parse_served_task_offsets(btf_path, pid_off, tgid_off))
		return false;
	return task_bytes_match_offsets(pid_off, tgid_off);
}
} // namespace

TEST_CASE("Fixed task slot serves the thread pointer at the exported offset")
{
	auto *task = reinterpret_cast<uint8_t *>(
		bpftime_get_current_task(0, 0, 0, 0, 0));
	REQUIRE(task != nullptr);
	REQUIRE(reinterpret_cast<uintptr_t>(task) % 64 == 0);
	REQUIRE(task == reinterpret_cast<uint8_t *>(
				bpftime_get_current_task(0, 0, 0, 0, 0)));
	void *const thread_pointer = __builtin_thread_pointer();
	void *observed = nullptr;
	memcpy(&observed, task + bpftime_get_current_task_tpbase_offset(),
	       sizeof(observed));
	REQUIRE(observed == thread_pointer);
	REQUIRE((size_t)bpftime_get_current_task_tpbase_offset() +
			sizeof(void *) <=
		bpftime::kTaskStorageSize);
	// A startup override relocates the thread-pointer slot. The layout is
	// resolved once on first use and survives fork(), so validate it in a
	// fresh exec'd process whose first call happens with the override set.
	const char *override_case = "Startup tpbase env override places the "
				    "thread pointer at offset 64";
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		setenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET", "64", 1);
		execl("/proc/self/exe", "bpftime_runtime_tests", override_case,
		      (char *)nullptr);
		_exit(127); // exec() failed
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("Startup tpbase env override places the thread pointer at offset 64")
{
	// Runs in the fresh process spawned by the fixed-slot test above. In a
	// normal suite run the override env is unset, so the case skips there.
	const char *env = getenv("BPFTIME_SYSTEM_ANALYSIS_TPBASE_OFFSET");
	if (env == nullptr || strcmp(env, "64") != 0)
		SKIP("requires a fresh process with the tpbase override set");
	auto *task = reinterpret_cast<uint8_t *>(
		bpftime_get_current_task(0, 0, 0, 0, 0));
	REQUIRE(task != nullptr);
	REQUIRE(bpftime_get_current_task_tpbase_offset() == 64);
	void *observed = nullptr;
	memcpy(&observed, task + 64, sizeof(observed));
	REQUIRE(observed == __builtin_thread_pointer());
}

TEST_CASE("Served host BTF offsets match the runtime-written task bytes",
	  "[task-identity]")
{
	// A readable host /sys/kernel/btf/vmlinux is passed through untouched,
	// so the BTF a client loads is that exact file. Parse pid/tgid from it
	// as a BPF consumer would, then confirm the runtime wrote the live
	// gettid()/getpid() at those same advertised offsets.
	if (access("/sys/kernel/btf/vmlinux", R_OK) != 0)
		SKIP("host vmlinux BTF is not readable in this sandbox");
	const auto &layout =
		bpftime::bpftime_resolve_current_task_btf_layout();
	REQUIRE(layout.use_host_btf);
	auto redirected =
		bpftime::resolve_redirected_path("/sys/kernel/btf/vmlinux");
	REQUIRE_FALSE(redirected.has_value());
	REQUIRE(task_bytes_match_served_btf("/sys/kernel/btf/vmlinux"));
	// The same advertised offsets stay correct on a worker thread and
	// after fork(): each context reads its own gettid()/getpid() through
	// the BTF a consumer loads, with no runtime-internal offset access.
	std::thread worker([&] {
		CHECK(task_bytes_match_served_btf("/sys/kernel/btf/vmlinux"));
	});
	worker.join();
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (!child)
		_exit(task_bytes_match_served_btf("/sys/kernel/btf/vmlinux") ?
			      0 :
			      1);
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("Missing host BTF serves synthetic offsets matching runtime bytes",
	  "[task-identity]")
{
	// The layout decision is cached on first use, so the fallback branch
	// runs in a fresh exec'd process whose first resolver call points at
	// a guaranteed-missing path. This needs no user namespaces, mounts or
	// id-map writes and works on every runner, including sandboxed ones.
	char exe_path[PATH_MAX];
	const ssize_t path_len =
		readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
	REQUIRE(path_len > 0);
	exe_path[path_len] = '\0';
	const char *fallback_case = "Synthetic BTF for a missing host path "
				    "matches the task bytes";
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		setenv("BPFTIME_TEST_MISSING_BTF", "1", 1);
		execl(exe_path, "bpftime_runtime_tests", fallback_case,
		      (char *)nullptr);
		_exit(127); // exec() failed
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFEXITED(status));
	REQUIRE(WEXITSTATUS(status) == 0);
}

TEST_CASE("Synthetic BTF for a missing host path matches the task bytes",
	  "[task-identity]")
{
	if (getenv("BPFTIME_TEST_MISSING_BTF") == nullptr)
		SKIP("runs only in the exec'd fallback-test child");
	// A guaranteed-missing path is the same unreadable-host condition the
	// resolver sees when the kernel exposes no vmlinux BTF.
	const auto &layout = bpftime::bpftime_resolve_current_task_btf_layout(
		"/nonexistent-bpftime/vmlinux.btf");
	REQUIRE_FALSE(layout.use_host_btf);
	REQUIRE(layout.pid_off == offsetof(bpftime::bpftime_task_struct, pid));
	REQUIRE(layout.tgid_off ==
		offsetof(bpftime::bpftime_task_struct, tgid));
	// Parse the exact blob the syscall server serves, straight from
	// memory, exactly as a BPF loader would via btf__new().
	std::string blob = bpftime::emit_synthetic_vmlinux_btf();
	struct btf *served =
		btf__new(blob.data(), static_cast<__u32>(blob.size()));
	REQUIRE(served != nullptr);
	REQUIRE(libbpf_get_error(served) == 0);
	long pid_off = -1, tgid_off = -1;
	REQUIRE(parse_task_offsets(served, pid_off, tgid_off));
	btf__free(served);
	REQUIRE(static_cast<uint32_t>(pid_off) == layout.pid_off);
	REQUIRE(static_cast<uint32_t>(tgid_off) == layout.tgid_off);
	// The runtime writes the live gettid()/getpid() at the offsets the
	// served BTF advertises, on the main thread and a worker thread.
	REQUIRE(task_bytes_match_offsets(pid_off, tgid_off));
	std::thread worker([&] {
		CHECK(task_bytes_match_offsets(pid_off, tgid_off));
	});
	worker.join();
}

TEST_CASE("Threads bind separate fixed slots and exited slots recycle zeroed",
	  "[task-identity]")
{
	constexpr size_t marker = offsetof(bpftime::bpftime_task_struct, comm);
	uintptr_t parent = reinterpret_cast<uintptr_t>(
		bpftime_get_current_task(0, 0, 0, 0, 0));
	uintptr_t a = 0, b = 0, recycled = 0;
	// Both workers hold their slot at the same time, so the freelist cannot
	// hand one worker a slot the other already released.
	std::atomic<int> bound{ 0 };
	auto hold_slot = [&](uintptr_t &slot) {
		auto *t = reinterpret_cast<uint8_t *>(
			bpftime_get_current_task(0, 0, 0, 0, 0));
		slot = reinterpret_cast<uintptr_t>(t);
		memset(t + marker, 0xAB, sizeof(uint64_t));
		bound.fetch_add(1, std::memory_order_acq_rel);
		while (bound.load(std::memory_order_acquire) < 2)
			;
	};
	std::thread first([&] { hold_slot(a); });
	std::thread second([&] { hold_slot(b); });
	first.join();
	second.join();
	REQUIRE(a != 0);
	REQUIRE(b != 0);
	REQUIRE(a != b);
	REQUIRE(a != parent);
	REQUIRE(b != parent);
	uint8_t comm[8] = {};
	std::thread([&] {
		auto *t = reinterpret_cast<uint8_t *>(
			bpftime_get_current_task(0, 0, 0, 0, 0));
		recycled = reinterpret_cast<uintptr_t>(t);
		memcpy(comm, t + marker, sizeof(comm));
	}).join();
	const bool reused = (recycled == a || recycled == b);
	REQUIRE(reused);
	for (uint8_t c : comm)
		REQUIRE(c == 0);
}

#if defined(__linux__) && defined(ENABLE_PROBE_READ_CHECK)
namespace
{
static void fill_rolling_pattern(uint8_t *p, size_t n)
{
	for (size_t i = 0; i < n; i++)
		p[i] = static_cast<uint8_t>(i * 31 + 7);
}
} // namespace

TEST_CASE("Probe window adapts descending reads within page bounds")
{
	struct restore_config {
		uint32_t saved = std::atomic_ref(bpftime::probe_read_window_config_snapshot).load();
		~restore_config() { std::atomic_ref(bpftime::probe_read_window_config_snapshot).store(saved); }
	} restore;
	bpftime::runtime_config cfg;
	bpftime::bpftime_set_probe_read_window_config(cfg);
	alignas(4096) uint64_t page[512] = {};
	auto read = [&](int slot) {
		uint64_t dst = 0;
		REQUIRE(bpftime_probe_read((uint64_t)&dst, 8, (uint64_t)(page + slot), 0, 0) == 0);
		return dst;
	};
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(read(255) == 0); // CFA - 8
		page[254] = page[253] = page[256] = 1;
		for (int slot : { 256, 254, 253 }) REQUIRE(read(slot) == 0);
		REQUIRE(read(231) == 0); // descending miss shifts lookbehind to 448 B
		page[207] = 2;
		REQUIRE(read(207) == 0);
		uint64_t large[128];
		REQUIRE(bpftime_probe_read((uint64_t)large, sizeof(large), (uint64_t)(page + 300), 0, 0) == 0);
		REQUIRE(read(270) == 0); // direction survives an exact large read
		page[246] = 5;
		REQUIRE(read(246) == 0);
	}
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(read(207) == 2); // next event fetches fresh bytes
		cfg.probe_read_window_bytes = 0;
		bpftime::bpftime_set_probe_read_window_config(cfg);
		page[207] = 3;
		REQUIRE(read(207) == 3); // disabling also bypasses a populated cache
	}
	cfg.probe_read_window_bytes = 512;
	cfg.probe_read_lookbehind_bytes = 0;
	bpftime::bpftime_set_probe_read_window_config(cfg);
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(read(255) == 0);
		page[254] = 4;
		REQUIRE(read(254) == 4); // zero lookbehind remains forward
	}
	const size_t page_size = sysconf(_SC_PAGESIZE);
	auto *pages = static_cast<uint64_t *>(mmap(nullptr, 3 * page_size, PROT_NONE,
		MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
	REQUIRE(pages != MAP_FAILED);
	REQUIRE(mprotect(pages + page_size / 8, page_size, PROT_READ | PROT_WRITE) == 0);
	bpftime::bpftime_set_probe_read_window_config(bpftime::runtime_config{});
	{
		bpftime::attach::attach_callback_scope scope;
		uint64_t dst[2];
		for (size_t slot : { page_size / 8, 2 * page_size / 8 - 1 })
			REQUIRE(bpftime_probe_read((uint64_t)dst, 8, (uint64_t)(pages + slot), 0, 0) == 0);
		REQUIRE(bpftime_probe_read((uint64_t)dst, 16, (uint64_t)(pages + 2 * page_size / 8 - 1), 0, 0) == -EFAULT);
	}
	REQUIRE(munmap(pages, 3 * page_size) == 0);
}

TEST_CASE("Test probe read-ahead serves overlapping reads in one event")
{
	const long page_size = sysconf(_SC_PAGESIZE);
	REQUIRE(page_size > 0);
	auto *page = static_cast<uint8_t *>(
		mmap(nullptr, (size_t)page_size, PROT_READ | PROT_WRITE,
		     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
	REQUIRE(page != MAP_FAILED);
	fill_rolling_pattern(page, (size_t)page_size);

	uint8_t dst[32] = {};
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		// First read populates the widened window.
		REQUIRE(bpftime_probe_read((uint64_t)dst, 16, (uint64_t)page, 0,
					   0) == 0);
		REQUIRE(std::memcmp(dst, page, 16) == 0);
		// Overlapping read is served from the captured window.
		std::memset(dst, 0, sizeof(dst));
		REQUIRE(bpftime_probe_read((uint64_t)dst, 16,
					   (uint64_t)(page + 8), 0, 0) == 0);
		REQUIRE(std::memcmp(dst, page + 8, 16) == 0);
		// Adjacent read inside the same page also hits the window.
		std::memset(dst, 0, sizeof(dst));
		REQUIRE(bpftime_probe_read((uint64_t)dst, 8,
					   (uint64_t)(page + 24), 0, 0) == 0);
		REQUIRE(std::memcmp(dst, page + 24, 8) == 0);
	}
	// Outside an event the helper keeps its direct path and fresh data.
	page[0] ^= 0x5A;
	std::memset(dst, 0, sizeof(dst));
	REQUIRE(bpftime_probe_read((uint64_t)dst, 8, (uint64_t)page, 0, 0) == 0);
	REQUIRE(dst[0] == page[0]);
	REQUIRE(munmap(page, (size_t)page_size) == 0);
}

TEST_CASE("Test probe read-ahead keeps one coherent view per event")
{
	alignas(32) uint64_t src[4] = { 1, 2, 3, 4 };
	uint64_t dst[4] = {};
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(dst[0] == 1);
		// A same-thread store during the event cannot change bytes the
		// window already captured: the event observes one coherent view.
		src[0] = 99;
		std::memset(dst, 0, sizeof(dst));
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(dst[0] == 1);
	}
	// A new event re-reads the current memory.
	std::memset(dst, 0, sizeof(dst));
	REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src), (uint64_t)src, 0,
				   0) == 0);
	REQUIRE(dst[0] == 99);
}

TEST_CASE("Test probe read-ahead is fresh across separate events")
{
	alignas(32) uint64_t src[4] = { 1, 2, 3, 4 };
	uint64_t dst[4] = {};
	// First event populates the window for this address.
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(dst[0] == 1);
	}
	// The target changes after the event finished.
	src[0] = 77;
	// A new event at the same overlapping address must observe the new
	// bytes, not the previous event's cached snapshot.
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		std::memset(dst, 0, sizeof(dst));
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(dst[0] == 77);
	}
}

TEST_CASE("Test probe read-ahead tolerates an inaccessible next page")
{
	const long page_size = sysconf(_SC_PAGESIZE);
	REQUIRE(page_size > 0);
	auto *pages = static_cast<uint8_t *>(
		mmap(nullptr, (size_t)page_size * 2, PROT_READ | PROT_WRITE,
		     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
	REQUIRE(pages != MAP_FAILED);
	fill_rolling_pattern(pages, (size_t)page_size);
	REQUIRE(mprotect(pages + page_size, (size_t)page_size, PROT_NONE) == 0);

	uint8_t dst[32] = {};
	{
		bpftime::attach::attach_callback_scope scope;
		// A legal read fully inside the readable page, adjacent to the
		// PROT_NONE boundary, must still succeed.
		uint8_t *near = pages + page_size - 16;
		REQUIRE(bpftime_probe_read((uint64_t)dst, 16, (uint64_t)near, 0,
					   0) == 0);
		REQUIRE(std::memcmp(dst, near, 16) == 0);
		// Reading the inaccessible page returns EFAULT, not a crash.
		REQUIRE(bpftime_probe_read((uint64_t)dst, 8,
					   (uint64_t)(pages + page_size), 0,
					   0) == -EFAULT);
	}
	REQUIRE(mprotect(pages + page_size, (size_t)page_size,
			 PROT_READ | PROT_WRITE) == 0);
	REQUIRE(munmap(pages, (size_t)page_size * 2) == 0);
}

TEST_CASE("Test probe read-ahead returns EFAULT for a bad source in an event")
{
	uint64_t dst[2] = {};
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(dst),
					   (uint64_t)nullptr, 0, 0) ==
		-EFAULT);
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(dst),
					   (uint64_t)0x1000, 0, 0) == -EFAULT);
	}
	// After a fault, a valid read in a later event still works.
	uint64_t src[2] = { 7, 8 };
	REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src), (uint64_t)src, 0,
				   0) == 0);
	REQUIRE(dst[0] == 7);
	REQUIRE(dst[1] == 8);
}

// Not gated on ENABLE_PROBE_WRITE_CHECK: read-window invalidation must run in
// bpftime_probe_write_user before both the fault-safe and raw-memcpy branches.
TEST_CASE("Test probe write invalidates the read-ahead window")
{
	uint64_t src[2] = { 11, 22 };
	uint64_t read_dst[2] = {};
	uint64_t new_values[2] = { 33, 44 };
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(bpftime_probe_read((uint64_t)read_dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(read_dst[0] == 11);
		// Overwrite the source through the fault-safe write helper.
		REQUIRE(bpftime_probe_write_user((uint64_t)src,
						  (uint64_t)new_values,
						  sizeof(new_values), 0, 0) == 0);
		// The window was invalidated, so the fresh value is observed.
		REQUIRE(bpftime_probe_read((uint64_t)read_dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(read_dst[0] == 33);
		REQUIRE(read_dst[1] == 44);
	}
}

TEST_CASE("Test probe read-ahead falls back for reads larger than the window")
{
	// 8192 bytes exceeds the 512-byte cap, so the exact path is used and the
	// result must match the source regardless of window state.
	constexpr size_t n = 8192;
	auto *src = new uint8_t[n];
	auto *dst = new uint8_t[n]();
	fill_rolling_pattern(src, n);
	{
		bpftime::attach::attach_callback_scope scope;
		// Prime the window with a small read first.
		REQUIRE(bpftime_probe_read((uint64_t)dst, 16, (uint64_t)src, 0,
					   0) == 0);
		std::memset(dst, 0, n);
		REQUIRE(bpftime_probe_read((uint64_t)dst, n, (uint64_t)src, 0,
					   0) == 0);
		REQUIRE(std::memcmp(dst, src, n) == 0);
		// A following small read still behaves correctly.
		std::memset(dst, 0, 16);
		REQUIRE(bpftime_probe_read((uint64_t)dst, 16, (uint64_t)src, 0,
					   0) == 0);
		REQUIRE(std::memcmp(dst, src, 16) == 0);
	}
	delete[] src;
	delete[] dst;
}

TEST_CASE("Test probe read-ahead keeps event coherence for direct stores")
{
	// A store that bypasses bpf_probe_write_user (e.g. a direct memory write)
	// is not observable until the next event: within an event the helper
	// presents one coherent snapshot.
	alignas(16) uint64_t src[2] = { 5, 6 };
	uint64_t dst[2] = {};
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(dst[0] == 5);
		src[0] = 42; // direct mutation, not through probe_write_user
		std::memset(dst, 0, sizeof(dst));
		REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src),
					   (uint64_t)src, 0, 0) == 0);
		REQUIRE(dst[0] == 5); // snapshot within the same event
	}
	std::memset(dst, 0, sizeof(dst));
	REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src), (uint64_t)src, 0,
				   0) == 0);
	REQUIRE(dst[0] == 42); // fresh fetch in the next event
}

TEST_CASE("Test probe read-ahead stays independent across threads")
{
	constexpr int kThreads = 8;
	constexpr int kIters = 2000;
	std::vector<std::thread> pool;
	std::atomic<int> failures{ 0 };
	for (int t = 0; t < kThreads; t++) {
		pool.emplace_back([t, &failures] {
			uint64_t src[64];
			for (uint64_t i = 0; i < 64; i++)
				src[i] = (uint64_t)t * 1000 + i;
			uint64_t dst[64] = {};
			for (int it = 0; it < kIters; it++) {
				{
					bpftime::attach::attach_callback_scope
						scope;
					for (size_t off = 0; off + 2 <= 64;
					     off += 2) {
						if (bpftime_probe_read(
							    (uint64_t)dst, 16,
							    (uint64_t)(src +
								       off),
							    0, 0) != 0 ||
						    dst[0] != src[off] ||
						    dst[1] != src[off + 1]) {
							failures.fetch_add(1);
							return;
						}
					}
				}
			}
		});
	}
	for (auto &th : pool)
		th.join();
	REQUIRE(failures.load() == 0);
}

TEST_CASE("Test probe read keeps fault-safe destination outside an event")
{
	// Without an attach scope the exact process_vm_readv path is used, so an
	// invalid destination returns -EFAULT instead of crashing the host.
	uint64_t src[2] = { 1, 2 };
	REQUIRE(bpftime_probe_read((uint64_t) nullptr, sizeof(src),
				   (uint64_t)src, 0, 0) == -EFAULT);
}

TEST_CASE("Test probe read-ahead fill returns EFAULT for a bad destination")
{
	// A read that fills the window lands the requested bytes through the
	// same process_vm_readv, so an invalid destination fails with -EFAULT
	// and leaves no window behind.
	alignas(16) uint64_t src[2] = { 1, 2 };
	uint64_t dst[2] = {};
	bpftime::attach::attach_callback_scope scope;
	REQUIRE(scope.entered());
	REQUIRE(bpftime_probe_read((uint64_t) nullptr, sizeof(src),
				   (uint64_t)src, 0, 0) == -EFAULT);
	REQUIRE(bpftime_probe_read((uint64_t)dst, sizeof(src), (uint64_t)src,
				   0, 0) == 0);
	REQUIRE(dst[0] == 1);
	REQUIRE(dst[1] == 2);
}

TEST_CASE("Test probe read-ahead pins the in-event destination trust contract")
{
	// A read served from the window (a hit) is landed by memcpy. The
	// destination is the BPF program's own trusted buffer; an intentionally
	// invalid destination on a hit is a contract violation that raises
	// SIGSEGV in the child, pinned here via fork so the test host lives.
	alignas(16) uint64_t src[2] = { 1, 2 };
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		signal(SIGSEGV, SIG_DFL);
		bpftime::attach::attach_callback_scope scope;
		if (!scope.entered())
			_exit(20);
		uint64_t dst[2] = {};
		if (bpftime_probe_read((uint64_t)dst, sizeof(src),
				       (uint64_t)src, 0, 0) != 0)
			_exit(22);
		// Never returns: window hit, invalid destination through memcpy.
		(void)bpftime_probe_read((uint64_t) nullptr, sizeof(src),
					 (uint64_t)src, 0, 0);
		_exit(21);
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(WTERMSIG(status) == SIGSEGV);
}

TEST_CASE("Test probe read-ahead returns EFAULT for a cross-page straddle")
{
	// A request that starts in a readable page but straddles into a PROT_NONE
	// page cannot use the page-clamped window and must fall back to the exact
	// syscall path, which reports -EFAULT for the unreadable tail.
	const long page_size = sysconf(_SC_PAGESIZE);
	REQUIRE(page_size > 0);
	auto *pages = static_cast<uint8_t *>(
		mmap(nullptr, (size_t)page_size * 2, PROT_READ | PROT_WRITE,
		     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
	REQUIRE(pages != MAP_FAILED);
	fill_rolling_pattern(pages, (size_t)page_size);
	REQUIRE(mprotect(pages + page_size, (size_t)page_size, PROT_NONE) == 0);

	auto *dst = new uint64_t[8]();
	// Place a 32-byte request 16 bytes before the protected boundary.
	void *straddle = pages + page_size - 16;
	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		REQUIRE(bpftime_probe_read((uint64_t)dst, 32, (uint64_t)straddle, 0,
					   0) == -EFAULT);
	}
	delete[] dst;
	REQUIRE(mprotect(pages + page_size, (size_t)page_size,
			 PROT_READ | PROT_WRITE) == 0);
	REQUIRE(munmap(pages, (size_t)page_size * 2) == 0);
}

__attribute__((noinline)) static void poison_caller_stack_upper32()
{
	volatile uint64_t scrub[64];
	for (auto &slot : scrub)
		slot = 0x7fffdead00000000ULL;
}

TEST_CASE("Test probe read and write pass 64-bit zero flags after dirty stack")
{
	const long page_size = sysconf(_SC_PAGESIZE);
	REQUIRE(page_size > 0);
	auto *pages = static_cast<uint8_t *>(
		mmap(nullptr, (size_t)page_size * 2, PROT_READ | PROT_WRITE,
		     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
	REQUIRE(pages != MAP_FAILED);
	uint64_t expected_a = 0x1122334455667788ULL;
	uint64_t expected_b = 0x8877665544332211ULL;
	std::memcpy(pages + 64, &expected_a, sizeof(expected_a));
	std::memcpy(pages + page_size + 64, &expected_b, sizeof(expected_b));

	uint64_t got_a = 0, got_b = 0;
	poison_caller_stack_upper32();
	REQUIRE(bpftime_probe_read((uint64_t)&got_a, sizeof(got_a),
				   (uint64_t)(pages + 64), 0, 0) == 0);
	REQUIRE(got_a == expected_a);

	{
		bpftime::attach::attach_callback_scope scope;
		REQUIRE(scope.entered());
		poison_caller_stack_upper32();
		REQUIRE(bpftime_probe_read((uint64_t)&got_a, sizeof(got_a),
					   (uint64_t)(pages + 64), 0, 0) == 0);
		poison_caller_stack_upper32();
		REQUIRE(bpftime_probe_read((uint64_t)&got_b, sizeof(got_b),
					   (uint64_t)(pages + page_size + 64),
					   0, 0) == 0);
	}
	REQUIRE(got_a == expected_a);
	REQUIRE(got_b == expected_b);

	uint64_t written = 0xaabbccddeeff0011ULL;
	poison_caller_stack_upper32();
	REQUIRE(bpftime_probe_write_user((uint64_t)(pages + 64),
					 (uint64_t)&written, sizeof(written), 0,
					 0) == 0);
	uint64_t check = 0;
	std::memcpy(&check, pages + 64, sizeof(check));
	REQUIRE(check == written);
	REQUIRE(munmap(pages, (size_t)page_size * 2) == 0);
}
#endif
#endif
