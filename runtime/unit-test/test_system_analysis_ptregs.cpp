/* SPDX-License-Identifier: MIT
 *
 * End-to-end coverage for the generic system-analysis primitives: upstream
 * analysis bytecode runs through probe-read synthetic windows and both
 * released SystemAnalysis layouts write their own map values.
 */
#include "catch2/catch_test_macros.hpp"

#if defined(__linux__) && (defined(__x86_64__) || defined(__aarch64__))
#include "bpftime_shm.hpp"
#include "syscall_context.hpp"
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <thread>
#include <cstdlib>
#include <cstring>
#include <linux/bpf.h>
#include <linux/filter.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

extern "C" uint64_t bpftime_get_current_task(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t);
extern "C" int64_t bpftime_probe_read(uint64_t, int64_t, uint64_t, uint64_t, uint64_t);

namespace
{
// Upstream SystemAnalysis layouts (support/ebpf/types.h).
struct analysis_value_144 {
	uint64_t address;
	uint32_t pid;
	int32_t error;
	uint8_t code[128];
};
struct analysis_value_152 {
	uint32_t type;
	uint32_t tid;
	uint32_t size;
	int32_t error;
	uint64_t address;
	uint8_t code[128];
};
static_assert(sizeof(analysis_value_144) == 144 && sizeof(analysis_value_152) == 152);
constexpr uint32_t SYS_ANALYSIS_READ_MEM = 1;
// Rootless synthetic id of syscalls/sys_enter_bpf (rootless_synthetic_id_for_event).
constexpr int32_t SYS_ENTER_BPF_SYNTHETIC_ID = 0x40000000 + 2 * (__NR_bpf + 1);
#if defined(__x86_64__)
constexpr uint64_t STUB_ADDR = bpftime::SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR;
#else
constexpr uint64_t STUB_ADDR = bpftime::SYNTHETIC_ARM64_TLS_SET_ADDR;
#endif

struct shm_test_fixture {
	std::string shm_name;
	bool initialized = false;

	shm_test_fixture()
	{
		shm_name = "bpftime-ptregs-test-" + std::to_string(getpid());
		REQUIRE(setenv("BPFTIME_GLOBAL_SHM_NAME", shm_name.c_str(),
				1) == 0);
		bpftime_destroy_global_shm();
		bpftime_initialize_global_shm(
			bpftime::shm_open_type::SHM_REMOVE_AND_CREATE);
		initialized = true;
	}

	~shm_test_fixture()
	{
		if (initialized) {
			bpftime_destroy_global_shm();
			bpftime_remove_global_shm();
			bpftime_initialize_global_shm(
				bpftime::shm_open_type::SHM_NO_CREATE);
		}
		unsetenv("BPFTIME_GLOBAL_SHM_NAME");
	}
};

using insn_vec = std::vector<bpf_insn>;
int load_prog(syscall_context &ctx, const insn_vec &code, bpf_prog_type type)
{
	union bpf_attr attr {};
	attr.prog_type = type;
	attr.insn_cnt = static_cast<uint32_t>(code.size());
	attr.insns = reinterpret_cast<uint64_t>(code.data());
	attr.license = reinterpret_cast<uint64_t>("GPL");
	int prog = ctx.handle_sysbpf(BPF_PROG_LOAD, &attr, sizeof(attr));
	REQUIRE(bpftime_is_prog_fd(prog));
	return prog;
}

int open_raw_tracepoint(syscall_context &ctx, int prog_fd, const char *name)
{
	union bpf_attr attr {};
	attr.raw_tracepoint.name = reinterpret_cast<uint64_t>(name);
	attr.raw_tracepoint.prog_fd = static_cast<uint32_t>(prog_fd);
	return ctx.handle_sysbpf(BPF_RAW_TRACEPOINT_OPEN, &attr, sizeof(attr));
}

int create_analysis_map(size_t value_size)
{
	bpftime::bpf_map_attr attr{};
	attr.type = BPF_MAP_TYPE_ARRAY;
	attr.key_size = sizeof(uint32_t);
	attr.value_size = static_cast<uint32_t>(value_size);
	attr.max_ents = 1;
	int fd = bpftime_maps_create(-1, "system_analysis", attr);
	REQUIRE(fd >= 0);
	return fd;
}

// Seeds the request, fires the bytecode via BPF_MAP_LOOKUP_ELEM and returns its value.
template <class T>
T run_analysis(syscall_context &ctx, int map_fd, const T &request)
{
	uint32_t key = 0;
	REQUIRE(bpftime_map_update_elem(map_fd, &key, &request, 0) == 0);
	T result{};
	union bpf_attr attr {};
	attr.map_fd = static_cast<uint32_t>(map_fd);
	attr.key = reinterpret_cast<uint64_t>(&key);
	attr.value = reinterpret_cast<uint64_t>(&result);
	REQUIRE(ctx.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &attr, sizeof(attr)) == 0);
	return result;
}

// 144-byte read_task_struct on raw_tracepoint/sys_enter (pid guard, task read).
insn_vec build_task144(int map_fd)
{
	return insn_vec{
		BPF_MOV64_REG(BPF_REG_7, BPF_REG_1), BPF_LD_MAP_FD(BPF_REG_1, map_fd), BPF_MOV64_REG(BPF_REG_2, BPF_REG_10), BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_ST_MEM(BPF_W, BPF_REG_2, 0, 0), BPF_EMIT_CALL(BPF_FUNC_map_lookup_elem), BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 20), BPF_MOV64_REG(BPF_REG_6, BPF_REG_0),
		BPF_LDX_MEM(BPF_W, BPF_REG_3, BPF_REG_6, 8), BPF_JMP_IMM(BPF_JEQ, BPF_REG_3, 0, 17), BPF_EMIT_CALL(BPF_FUNC_get_current_pid_tgid), BPF_ALU32_IMM(BPF_AND, BPF_REG_0, -1),
		BPF_JMP_REG(BPF_JNE, BPF_REG_3, BPF_REG_0, 14), BPF_LDX_MEM(BPF_DW, BPF_REG_7, BPF_REG_7, 0), BPF_EMIT_CALL(BPF_FUNC_get_current_task), BPF_MOV64_REG(BPF_REG_8, BPF_REG_0),
		BPF_LDX_MEM(BPF_DW, BPF_REG_9, BPF_REG_6, 0), (struct bpf_insn){ .code = (uint8_t)(BPF_ALU64 | BPF_ADD | BPF_X), .dst_reg = BPF_REG_8, .src_reg = BPF_REG_9 }, BPF_STX_MEM(BPF_DW, BPF_REG_6, BPF_REG_7, 0), BPF_MOV64_REG(BPF_REG_1, BPF_REG_6),
		BPF_ALU64_IMM(BPF_ADD, BPF_REG_1, 16), BPF_MOV64_IMM(BPF_REG_2, 128), BPF_MOV64_REG(BPF_REG_3, BPF_REG_8), BPF_EMIT_CALL(BPF_FUNC_probe_read_kernel),
		BPF_STX_MEM(BPF_W, BPF_REG_6, BPF_REG_0, 12), BPF_MOV64_IMM(BPF_REG_0, 0), BPF_ST_MEM(BPF_W, BPF_REG_6, 8, 0), BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
}

// 152-byte read_kernel_memory on sys_enter_bpf (tid/type guard, size clamp).
insn_vec build_mem152(int map_fd)
{
	return insn_vec{
		BPF_LD_MAP_FD(BPF_REG_1, map_fd), BPF_MOV64_REG(BPF_REG_2, BPF_REG_10), BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4), BPF_ST_MEM(BPF_W, BPF_REG_2, 0, 0),
		BPF_EMIT_CALL(BPF_FUNC_map_lookup_elem), BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, 17), BPF_MOV64_REG(BPF_REG_6, BPF_REG_0), BPF_LDX_MEM(BPF_W, BPF_REG_2, BPF_REG_6, 0),
		BPF_JMP_IMM(BPF_JNE, BPF_REG_2, SYS_ANALYSIS_READ_MEM, 14), BPF_EMIT_CALL(BPF_FUNC_get_current_pid_tgid), BPF_ALU32_IMM(BPF_AND, BPF_REG_0, -1), BPF_LDX_MEM(BPF_W, BPF_REG_3, BPF_REG_6, 4),
		BPF_JMP_REG(BPF_JNE, BPF_REG_3, BPF_REG_0, 10), BPF_LDX_MEM(BPF_W, BPF_REG_2, BPF_REG_6, 8), BPF_JMP_IMM(BPF_JLE, BPF_REG_2, 128, 1), BPF_MOV64_IMM(BPF_REG_2, 128),
		BPF_MOV64_REG(BPF_REG_1, BPF_REG_6), BPF_ALU64_IMM(BPF_ADD, BPF_REG_1, 24), BPF_LDX_MEM(BPF_DW, BPF_REG_3, BPF_REG_6, 16), BPF_EMIT_CALL(BPF_FUNC_probe_read_kernel),
		BPF_STX_MEM(BPF_W, BPF_REG_6, BPF_REG_0, 12), BPF_MOV64_IMM(BPF_REG_0, 0), BPF_ST_MEM(BPF_W, BPF_REG_6, 4, 0), BPF_MOV64_IMM(BPF_REG_0, 0),
		BPF_EXIT_INSN(),
	};
}

// Copies 8-byte context fields (ctx offset -> value slot i) into the map value.
insn_vec build_ctx_copy(int map_fd, std::initializer_list<int16_t> ctx_offsets)
{
	insn_vec code{
		BPF_MOV64_REG(BPF_REG_6, BPF_REG_1), BPF_LD_MAP_FD(BPF_REG_1, map_fd), BPF_MOV64_REG(BPF_REG_2, BPF_REG_10), BPF_ALU64_IMM(BPF_ADD, BPF_REG_2, -4),
		BPF_ST_MEM(BPF_W, BPF_REG_2, 0, 0), BPF_EMIT_CALL(BPF_FUNC_map_lookup_elem), BPF_JMP_IMM(BPF_JEQ, BPF_REG_0, 0, (int16_t)(2 * ctx_offsets.size())),
	};
	int16_t slot = 0;
	for (int16_t off : ctx_offsets) {
		code.push_back(BPF_LDX_MEM(BPF_DW, BPF_REG_7, BPF_REG_6, off));
		code.push_back(BPF_STX_MEM(BPF_DW, BPF_REG_0, BPF_REG_7, slot));
		slot += 8;
	}
	code.push_back(BPF_MOV64_IMM(BPF_REG_0, 0));
	code.push_back(BPF_EXIT_INSN());
	return code;
}
} // namespace

TEST_CASE("generic system-analysis primitives serve both released layouts",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	syscall_context ctx;
	// Start the session first: its reset would drop maps created below.
	ctx.try_startup();
	auto probe_read = [](void *d, size_t n, uint64_t a) { return bpftime_probe_read(reinterpret_cast<uint64_t>(d), n, a, 0, 0); };
	// Canonical task window, entry-stack slot, and -EFAULT at both edges.
	const uint64_t task = bpftime_get_current_task(0, 0, 0, 0, 0);
	REQUIRE(task == bpftime::SYNTHETIC_CURRENT_TASK_ADDR);
	uint64_t stack_base = 0;
	REQUIRE(probe_read(&stack_base, sizeof(stack_base), task + bpftime_get_current_task_stack_offset()) == 0);
	REQUIRE(stack_base == bpftime::SYNTHETIC_TASK_STACK_ADDR);
	uint8_t dst[16] = {};
	REQUIRE(probe_read(dst, sizeof(dst), task + bpftime::SYNTHETIC_CURRENT_TASK_SIZE - 4) == -EFAULT);
	// A sub-stub read returns the stub prefix and leaves the rest untouched.
	uint8_t short_dst[8];
	memset(short_dst, 0xab, sizeof(short_dst));
	REQUIRE(probe_read(short_dst, 3, STUB_ADDR) == 0);
#if defined(__x86_64__)
	REQUIRE(short_dst[0] == 0x48);
	REQUIRE(short_dst[1] == 0x89);
	REQUIRE(short_dst[2] == 0xb7);
#else
	const uint32_t arm64_insn =
		0xf9400000U |
		(((static_cast<uint32_t>(
			   bpftime_get_current_task_tpbase_offset()) /
		   8U) & 0xfffU) << 10);
	REQUIRE(memcmp(short_dst, &arm64_insn, 3) == 0);
#endif
	REQUIRE(short_dst[3] == 0xab);
	// 144-byte pid layout on raw sys_enter; a mismatched pid is skipped.
	int map144 = create_analysis_map(sizeof(analysis_value_144));
	int handle = open_raw_tracepoint(ctx, load_prog(ctx, build_task144(map144), BPF_PROG_TYPE_RAW_TRACEPOINT), "sys_enter");
	REQUIRE(handle >= 0);
	analysis_value_144 req144{};
	req144.pid = static_cast<uint32_t>(getpid());
	req144.address = static_cast<uint64_t>(bpftime_get_current_task_tpbase_offset());
	analysis_value_144 res144 = run_analysis(ctx, map144, req144);
	REQUIRE((res144.pid == 0 && res144.error == 0));
	REQUIRE(res144.address == bpftime::SYNTHETIC_TASK_STACK_ADDR + bpftime::SYNTHETIC_PTREGS_OFFSET);
	uint64_t thread_pointer = 0;
	memcpy(&thread_pointer, res144.code, sizeof(thread_pointer));
	REQUIRE(thread_pointer == reinterpret_cast<uint64_t>(__builtin_thread_pointer()));
	req144.pid = static_cast<uint32_t>(getpid()) + 1;
	REQUIRE(run_analysis(ctx, map144, req144).pid == req144.pid);
	REQUIRE(ctx.handle_close(handle) == 0);
	// 152-byte tid layout on sys_enter_bpf: size clamp and tpbase stub.
	int map152 = create_analysis_map(sizeof(analysis_value_152));
	int perf_fd = bpftime_tracepoint_create(-1, -1, SYS_ENTER_BPF_SYNTHETIC_ID);
	REQUIRE(perf_fd >= 0);
	union bpf_attr link_attr {};
	link_attr.link_create.prog_fd = static_cast<uint32_t>(
		load_prog(ctx, build_mem152(map152), BPF_PROG_TYPE_TRACEPOINT));
	link_attr.link_create.target_fd = static_cast<uint32_t>(perf_fd);
	link_attr.link_create.attach_type = BPF_PERF_EVENT;
	int link_fd = ctx.handle_sysbpf(BPF_LINK_CREATE, &link_attr, sizeof(link_attr));
	REQUIRE(link_fd >= 0);
	analysis_value_152 req152{};
	req152.type = SYS_ANALYSIS_READ_MEM;
	req152.tid = static_cast<uint32_t>(syscall(SYS_gettid));
	req152.size = 256; // exercises the MIN(size, 128) clamp
	req152.address = STUB_ADDR;
	analysis_value_152 res152 = run_analysis(ctx, map152, req152);
	REQUIRE((res152.tid == 0 && res152.error == 0 && res152.code[127] == 0));
#if defined(__x86_64__)
	uint32_t off;
	memcpy(&off, res152.code + 3, sizeof(off));
#else
	uint32_t insn;
	memcpy(&insn, res152.code, sizeof(insn));
	uint32_t off = ((insn >> 10) & 0xfffU) * 8U;
#endif
	REQUIRE(off == static_cast<uint32_t>(bpftime_get_current_task_tpbase_offset()));
	REQUIRE(ctx.handle_close(link_fd) == 0);
}

TEST_CASE("sys_enter contexts carry the emulated bpf() call",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	syscall_context ctx;
	// Start the session first: its reset would drop maps created below.
	ctx.try_startup();
	struct slots { uint64_t v[18]; } request{};
	// raw_tracepoint/sys_enter: args[0] = pt_regs, args[1] = syscall nr.
	int raw_map = create_analysis_map(sizeof(slots));
	int raw_prog = load_prog(ctx, build_ctx_copy(raw_map, { 0, 8 }), BPF_PROG_TYPE_RAW_TRACEPOINT);
	int handle = open_raw_tracepoint(ctx, raw_prog, "sys_enter");
	REQUIRE(handle >= 0);
	// The attach holds its own compiled program, as a kernel link holds
	// the prog: lookups keep firing after the prog fd is closed.
	REQUIRE(ctx.handle_close(raw_prog) == 0);
	slots raw = run_analysis(ctx, raw_map, request);
	REQUIRE(raw.v[0] == bpftime::SYNTHETIC_TASK_STACK_ADDR + bpftime::SYNTHETIC_PTREGS_OFFSET);
	REQUIRE(raw.v[1] == (uint64_t)__NR_bpf);
	REQUIRE(ctx.handle_close(handle) == 0);
	// tracepoint/syscalls/sys_enter_bpf: common_pid, nr, (cmd, attr, size).
	int tp_map = create_analysis_map(sizeof(slots));
	int perf_fd = bpftime_tracepoint_create(-1, -1, SYS_ENTER_BPF_SYNTHETIC_ID);
	REQUIRE(perf_fd >= 0);
	union bpf_attr link_attr {};
	link_attr.link_create.prog_fd = static_cast<uint32_t>(load_prog(ctx, build_ctx_copy(tp_map, { 0, 8, 16, 24, 32 }), BPF_PROG_TYPE_TRACEPOINT));
	link_attr.link_create.target_fd = static_cast<uint32_t>(perf_fd);
	link_attr.link_create.attach_type = BPF_PERF_EVENT;
	int link_fd = ctx.handle_sysbpf(BPF_LINK_CREATE, &link_attr, sizeof(link_attr));
	REQUIRE(link_fd >= 0);
	slots tp = run_analysis(ctx, tp_map, request);
	REQUIRE((tp.v[0] >> 32) == static_cast<uint64_t>(syscall(SYS_gettid)));
	REQUIRE(tp.v[1] == (uint64_t)__NR_bpf);
	REQUIRE(tp.v[2] == (uint64_t)BPF_MAP_LOOKUP_ELEM);
	REQUIRE(tp.v[3] != 0); // the caller's bpf_attr pointer
	REQUIRE(tp.v[4] == sizeof(union bpf_attr));
	REQUIRE(ctx.handle_close(link_fd) == 0);
}

TEST_CASE("analysis slots are reclaimed while lookups fire concurrently",
	  "[syscall-server][system-analysis]")
{
	shm_test_fixture fixture;
	syscall_context ctx;
	ctx.try_startup();
	int map_fd = create_analysis_map(sizeof(analysis_value_144));
	constexpr int SLOT_COUNT = 16;
	auto open_attach = [&] {
		int prog_fd = load_prog(ctx, build_task144(map_fd),
					BPF_PROG_TYPE_RAW_TRACEPOINT);
		return open_raw_tracepoint(ctx, prog_fd, "sys_enter");
	};
	std::array<int, SLOT_COUNT> handles{};
	for (int &handle : handles)
		REQUIRE((handle = open_attach()) >= 0);
	std::atomic<bool> stop{ false };
	std::array<std::thread, 4> workers;
	for (auto &worker : workers)
		worker = std::thread([&] {
			uint32_t key = 0;
			analysis_value_144 out{};
			union bpf_attr attr {};
			attr.map_fd = static_cast<uint32_t>(map_fd);
			attr.key = reinterpret_cast<uint64_t>(&key);
			attr.value = reinterpret_cast<uint64_t>(&out);
			while (!stop.load(std::memory_order_relaxed))
				(void)ctx.handle_sysbpf(BPF_MAP_LOOKUP_ELEM,
							&attr, sizeof(attr));
		});
	// Close must retire every slot despite lookup threads pinning entries,
	// and make bounded progress: a pin lasts one terminating program run,
	// so draining all 16 slots under continuous fire cannot hang.
	auto close_start = std::chrono::steady_clock::now();
	for (int handle : handles)
		REQUIRE(ctx.handle_close(handle) == 0);
	REQUIRE(std::chrono::steady_clock::now() - close_start <
		std::chrono::seconds(30));
	stop.store(true);
	for (auto &worker : workers)
		worker.join();
	// A leaked BUSY slot would stop the table before all 16 reopen.
	for (int &handle : handles)
		REQUIRE((handle = open_attach()) >= 0);
	for (int handle : handles)
		REQUIRE(ctx.handle_close(handle) == 0);
}
#endif
