// SPDX-License-Identifier: MIT
#include "catch2/catch_test_macros.hpp"

#if defined(__linux__)
#include "bpftime_shm.h"
#include "syscall_context.hh"
#include "shm_allocation_test_paths.hpp"
#include "test_fixtures.hh"
#include "synthetic_kallsyms.hh"
#include <catch2/generators/catch_generators.hpp>
#include <cstdint>
#include <cstring>
#include <linux/bpf.h>
#include <unistd.h>

#if defined(__x86_64__) || defined(__aarch64__)
TEST_CASE("syscall entry programs own the analysis map layout",
	  "[syscall-server][system-analysis]")
{
	scoped_test_shm fixture("bpftime-ptregs-test");
	syscall_context ctx;
	REQUIRE(ctx.try_startup());
	// The two 152-byte formats have distinct field order.
	struct Layout {
		int16_t bytes, addr, requester, error, code;
	};
	const auto [bytes, addr, requester, error, code] = GENERATE(
		Layout{ 144, 0, 8, 12, 16 }, Layout{ 152, 0, 12, 16, 20 },
		Layout{ 152, 16, 4, 12, 24 });
	const bool raw = GENERATE(false, true);
	CAPTURE(bytes, addr, raw);
	auto attr = make_test_array_map_attr(1);
	attr.value_size = bytes;
	int map = bpftime_maps_create(-1, "system_analysis", attr);
	REQUIRE(map >= 0);

	// Look up key zero, read task->stack or kernel text, then acknowledge
	// the request in the map. Only the raw hook returns the entry registers.
	const bpf_insn insns[] = {
		{ 0x79, 7, 1 }, // ctx->args[0]
		{ 0x62, 10, 0, -4, 0 },
		{ 0xbf, 2, 10 }, { 0x07, 2, 0, 0, -4 },
		{ 0x18, 1, BPF_PSEUDO_MAP_FD, 0, map }, {},
		{ 0x85, 0, 0, 0, BPF_FUNC_map_lookup_elem },
		{ 0x15, 0, 0, 13, 0 },
		{ 0xbf, 6, 0 },
		raw ? bpf_insn{ 0x85, 0, 0, 0, BPF_FUNC_get_current_task } :
		      bpf_insn{ 0xb7 }, // absolute address
		{ 0x79, 3, 6, addr },
		{ 0x15, 0, 0, 2, 0 },
		{ 0x0f, 3, 0 }, // task + address
		{ 0x7b, 6, 7, addr }, // address = regs
		{ 0xbf, 1, 6 }, { 0x07, 1, 0, 0, code },
		bytes == 144 ? bpf_insn{ 0xb7, 2, 0, 0, 128 } :
			       bpf_insn{ 0x61, 2, 6, 8 },
		{ 0x85, 0, 0, 0, BPF_FUNC_probe_read_kernel },
		{ 0x63, 6, 0, error },
		{ 0x62, 6, 0, requester, 0 },
		{ 0xb7 }, { 0x95 },
	};
	union bpf_attr load {};
	load.prog_type = raw ? BPF_PROG_TYPE_RAW_TRACEPOINT :
			       BPF_PROG_TYPE_TRACEPOINT;
	load.insn_cnt = std::size(insns);
	load.insns = (uintptr_t)insns;
	int prog = ctx.handle_sysbpf(BPF_PROG_LOAD, &load, sizeof(load));
	REQUIRE(prog >= 0);
	union bpf_attr attach {};
	if (raw) {
		attach.raw_tracepoint.name = (uintptr_t)"sys_enter";
		attach.raw_tracepoint.prog_fd = prog;
	} else {
		perf_event_attr event{};
		event.type = PERF_TYPE_TRACEPOINT;
		event.config = 0x40000000 + 2 * (SYS_bpf + 1);
		int fd = ctx.handle_perfevent(&event, -1, 0, -1, 0);
		REQUIRE(fd >= 0);
		attach.link_create.prog_fd = prog;
		attach.link_create.target_fd = fd;
		attach.link_create.attach_type = BPF_PERF_EVENT;
	}
	auto cmd = raw ? BPF_RAW_TRACEPOINT_OPEN : BPF_LINK_CREATE;
	int link = ctx.handle_sysbpf(cmd, &attach, sizeof(attach));
	REQUIRE(link >= 0);
	// Newer loaders drop the program fd as soon as the link owns it.
	if (addr != 0)
		REQUIRE(ctx.handle_close(prog) == 0);
#if defined(__x86_64__)
	constexpr auto text = bpftime::SYNTHETIC_X86_FSBASE_WRITE_TASK_ADDR;
#else
	constexpr auto text = bpftime::SYNTHETIC_ARM64_TLS_SET_ADDR;
#endif
	uint32_t key = 0, value[152 / sizeof(uint32_t)]{};
	uint64_t address = raw ? uint16_t(bpftime_config()->task_offsets) : text;
	if (addr != 0)
		value[0] = raw ? 2 : 1;
	memcpy(value + addr / 4, &address, sizeof(address));
	if (bytes == 152)
		value[2] = 8;
	value[requester / 4] = getpid();
	value[error / 4] = -1;
	REQUIRE(bpftime_map_update_elem(map, &key, value, 0) == 0);
	union bpf_attr lookup {};
	lookup.map_fd = map;
	lookup.key = (uintptr_t)&key;
	lookup.value = (uintptr_t)value;
	REQUIRE(ctx.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &lookup, sizeof(lookup)) == 0);
	REQUIRE(value[requester / 4] == 0);
	REQUIRE(value[error / 4] == 0);
	uint64_t data, expected;
	memcpy(&data, value + code / 4, 8);
	memcpy(&address, value + addr / 4, 8);
	REQUIRE(data != 0);
	if (raw) {
		REQUIRE(address == data + 4096);
	} else {
		REQUIRE(bpftime_probe_read((uintptr_t)&expected, 8, text, 0, 0) == 0);
		REQUIRE(data == expected);
	}
	REQUIRE(ctx.handle_close(link) == 0);
	value[requester / 4] = getpid();
	REQUIRE(bpftime_map_update_elem(map, &key, value, 0) == 0);
	REQUIRE(ctx.handle_sysbpf(BPF_MAP_LOOKUP_ELEM, &lookup, sizeof(lookup)) == 0);
	REQUIRE(value[requester / 4] == uint32_t(getpid()));
	if (addr == 0)
		REQUIRE(ctx.handle_close(prog) == 0);
	REQUIRE_FALSE(bpftime_handler(prog, 3));
	REQUIRE(ctx.handle_close(map) == 0);
}

TEST_CASE("Server publishes task offsets to a separate runtime", "[task-shm]")
{
	unsetenv("BPFTIME_RUN_WITH_KERNEL");
	scoped_test_shm fixture("bpftime-task");
	auto pid = fork();
	REQUIRE(pid >= 0);
	if (!pid) {
		setenv("LD_PRELOAD", BPFTIME_SYSCALL_SERVER_LIBRARY, 1);
		execl(BPFTIME_TEST_LOADER, "loader", nullptr);
		_exit(127);
	}
	int status;
	REQUIRE(waitpid(pid, &status, 0) == pid);
	REQUIRE(status == 0);
	auto fields = bpftime_config()->task_offsets;
	if ((fields >> 32) == UINT32_MAX)
		SKIP("No host task layout available");
	auto task = bpftime_get_current_task(0, 0, 0, 0, 0);
	REQUIRE(task != 0);
	auto read = [&](int shift, size_t width = 8) {
		uint64_t value = 0;
		REQUIRE(bpftime_probe_read((uintptr_t)&value, width,
				task + uint16_t(fields >> shift), 0, 0) == 0);
		return value;
	};
	REQUIRE(read(32, 4) == syscall(SYS_gettid));
	REQUIRE(read(48, 4) == getpid());
	REQUIRE(read(16) == (uintptr_t)__builtin_thread_pointer());
	auto stack = read(0);
	REQUIRE(stack != 0);
	REQUIRE(*reinterpret_cast<uint64_t *>(stack + 4096) == 0);
}
#endif
#endif
