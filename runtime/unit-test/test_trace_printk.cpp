/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "bpftime_shm_internal.hpp"
#include "common_def.hpp"
#include "catch2/catch_test_macros.hpp"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ebpf_inst.h>
#include <fcntl.h>
#include <iterator>
#include <set>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
uint64_t bpftime_trace_printk(uint64_t fmt, uint64_t fmt_size, uint64_t p1,
			      uint64_t p2, uint64_t p3);
uint64_t bpftime_trace_vprintk(uint64_t fmt, uint64_t fmt_size, uint64_t data,
			       uint64_t data_len);
}

namespace
{
using namespace bpftime;
// Every case runs against a freshly created segment so the trace pipe starts
// empty and parallel test processes never share a segment.
struct trace_pipe_fixture {
	::shm_remove remover{ std::string(get_global_shm_name()) };
	trace_pipe_fixture()
	{
		bpftime_initialize_global_shm(
			shm_open_type::SHM_REMOVE_AND_CREATE);
	}
	~trace_pipe_fixture()
	{
		bpftime_destroy_global_shm();
	}
	const bpftime::bpftime_trace_pipe *pipe() const
	{
		return bpftime::shm_holder.global_shared_memory
			.get_trace_pipe();
	}
	std::string drain()
	{
		std::string out;
		char buf[bpftime::bpftime_trace_pipe::TRACE_PIPE_MSG_MAX];
		uint64_t seq = 0;
		while (size_t n = pipe()->read(seq, buf, sizeof(buf)))
			out.append(buf, n);
		return out;
	}
};

// Run fn with both stdout and stderr redirected into a non-blocking pipe and
// return everything the process wrote. Keep fn free of Catch2 assertions:
// success reporters would otherwise write into the captured pipe.
template <typename F> std::string capture_host_stdio(F &&fn)
{
	int saved_out = dup(STDOUT_FILENO);
	int saved_err = dup(STDERR_FILENO);
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	REQUIRE(fcntl(pipefd[0], F_SETFL, O_NONBLOCK) == 0);
	REQUIRE(dup2(pipefd[1], STDOUT_FILENO) >= 0);
	REQUIRE(dup2(pipefd[1], STDERR_FILENO) >= 0);
	close(pipefd[1]);
	fn();
	fflush(stdout);
	fflush(stderr);
	REQUIRE(dup2(saved_out, STDOUT_FILENO) >= 0);
	REQUIRE(dup2(saved_err, STDERR_FILENO) >= 0);
	close(saved_out);
	close(saved_err);
	std::string out;
	char buf[256];
	ssize_t n;
	while ((n = read(pipefd[0], buf, sizeof(buf))) > 0)
		out.append(buf, static_cast<size_t>(n));
	close(pipefd[0]);
	return out;
}

std::vector<std::string> split_lines(const std::string &s)
{
	std::vector<std::string> lines;
	size_t start = 0;
	for (size_t i = 0; i <= s.size(); ++i) {
		if (i == s.size() || s[i] == '\n') {
			if (i > start)
				lines.emplace_back(s.substr(start, i - start));
			start = i + 1;
		}
}
	return lines;
}
} // namespace

// bpf_trace_printk is dispatched by the eBPF VMs as a fixed five-register
// call. On Darwin ARM64 a variadic callee reads its "..." arguments from the
// stack, so a C variadic signature loses p1..p3 (stack garbage). The helper
// takes explicit fixed parameters and publishes the exact values into the
// shared-memory trace pipe without touching host stdio.
TEST_CASE("bpf_trace_printk publishes explicit arguments to the trace pipe",
	  "[helpers][trace_printk]")
{
	trace_pipe_fixture fixture;
	static constexpr const char fmt[] = "p1=%llu p2=%llu p3=%llu\n";
	static constexpr const char expected[] =
		"p1=1122334455 p2=2233445566 p3=3344556677\n";
	uint64_t helper_rc = 0;
	auto host_stdio = capture_host_stdio([&] {
		helper_rc = bpftime_trace_printk(
			reinterpret_cast<uint64_t>(fmt), sizeof(fmt),
			1122334455, 2233445566, 3344556677);
	});
	REQUIRE(host_stdio.empty());
	REQUIRE(helper_rc == sizeof(expected) - 1);
	REQUIRE(fixture.drain() == expected);
}

// libbpf's bpf_printk() calls bpf_trace_vprintk (helper 177) when it is given
// more than three arguments; such programs used to fail to load (#1244).
TEST_CASE("bpf_trace_vprintk publishes an argument array to the trace pipe",
	  "[helpers][trace_printk]")
{
	trace_pipe_fixture fixture;
	static const char fmt[] = "%d %s %llx %u %c\n";
	static const char name[] = "comm";
	static const uint64_t args[] = { (uint64_t)-7, (uint64_t)name, 0xabcU,
					 4294967295U, 'z' };
	static constexpr const char expected[] = "-7 comm abc 4294967295 z\n";

	SECTION("a program calling helper 177 loads and runs")
	{
		auto lo = [](const void *p) {
			return (int32_t)(uint32_t)(uintptr_t)p;
		};
		auto hi = [](const void *p) {
			return (int32_t)(uint32_t)((uintptr_t)p >> 32);
		};
		const ebpf_inst insns[] = {
			{ EBPF_OP_LDDW, 1, 0, 0, lo(fmt) },
			{ 0, 0, 0, 0, hi(fmt) },
			{ EBPF_OP_MOV64_IMM, 2, 0, 0, sizeof(fmt) },
			{ EBPF_OP_LDDW, 3, 0, 0, lo(args) },
			{ 0, 0, 0, 0, hi(args) },
			{ EBPF_OP_MOV64_IMM, 4, 0, 0, sizeof(args) },
			{ EBPF_OP_CALL, 0, 0, 0, 177 },
			{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		};
		bpftime::runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime::bpftime_prog prog(insns, std::size(insns),
					   "trace_vprintk", std::move(config));
		REQUIRE(bpftime::bpftime_helper_group::
				get_kernel_utils_helper_group()
					.add_helper_group_to_prog(&prog) == 0);
		REQUIRE(prog.bpftime_prog_load(false) == 0);
		uint64_t ret = 0, ctx = 0;
		int exec_rc = -1;
		auto host_stdio = capture_host_stdio([&] {
			exec_rc = prog.bpftime_prog_exec(&ctx, sizeof(ctx),
							 &ret);
		});
		REQUIRE(exec_rc == 0);
		REQUIRE(host_stdio.empty());
		REQUIRE(fixture.drain() == expected);
		REQUIRE(ret == sizeof(expected) - 1);
	}

	SECTION("arguments the kernel rejects return -EINVAL and publish nothing")
	{
		auto call = [](const char *f, size_t f_size, const void *data,
			       uint64_t len) {
			return (int64_t)bpftime_trace_vprintk(
				(uint64_t)f, f_size, (uint64_t)data, len);
		};
		static const uint64_t many[13] = {};
		static const char unterminated[] = { '%', 'd' };
		// data_len not a multiple of 8, over 12 arguments, or no data.
		REQUIRE(call(fmt, sizeof(fmt), args, 12) == -EINVAL);
		REQUIRE(call("%d\n", 4, many, sizeof(many)) == -EINVAL);
		REQUIRE(call("%d\n", 4, nullptr, 8) == -EINVAL);
		// More conversions than arguments, a conversion the kernel
		// does not support, and a format without its terminator.
		REQUIRE(call(fmt, sizeof(fmt), args, 32) == -EINVAL);
		REQUIRE(call("%n\n", 4, args, 8) == -EINVAL);
		REQUIRE(call("%*d\n", 5, args, 16) == -EINVAL);
		REQUIRE(call(unterminated, sizeof(unterminated), args, 8) ==
			-EINVAL);
		REQUIRE(fixture.drain().empty());
	}
}

TEST_CASE("trace pipe truncates messages at 512 bytes",
	  "[helpers][trace_printk]")
{
	trace_pipe_fixture fixture;
	const std::string big(600, 'A');
	uint64_t rc = bpftime_trace_printk(
		reinterpret_cast<uint64_t>(big.c_str()), big.size() + 1, 0, 0,
		0);
	REQUIRE(rc == bpftime::bpftime_trace_pipe::TRACE_PIPE_MSG_MAX);
	const std::string got = fixture.drain();
	REQUIRE(got.size() ==
		bpftime::bpftime_trace_pipe::TRACE_PIPE_MSG_MAX);
	REQUIRE(got == std::string(
			       bpftime::bpftime_trace_pipe::TRACE_PIPE_MSG_MAX,
			       'A'));
}

TEST_CASE("trace pipe keeps only the newest slots after wraparound",
	  "[helpers][trace_printk]")
{
	trace_pipe_fixture fixture;
	constexpr uint32_t slots =
		bpftime::bpftime_trace_pipe::TRACE_PIPE_SLOTS;
	static constexpr const char fmt[] = "msg-%03d\n";
	for (int i = 0; i < 200; ++i)
		bpftime_trace_printk(reinterpret_cast<uint64_t>(fmt),
				     sizeof(fmt), i, 0, 0);
	const std::vector<std::string> lines = split_lines(fixture.drain());
	REQUIRE(lines.size() == slots);
	REQUIRE(lines.front() == "msg-136");
	REQUIRE(lines.back() == "msg-199");
}

TEST_CASE("trace pipe skips a slot whose writer died before publishing",
	  "[helpers][trace_printk]")
{
	trace_pipe_fixture fixture;
	static constexpr const char fmt[] = "m%d\n";
	for (int i = 1; i <= 3; ++i)
		bpftime_trace_printk(reinterpret_cast<uint64_t>(fmt),
				     sizeof(fmt), i, 0, 0);
	// Simulate a SIGKILL between reserving ticket 4 and publishing it: the
	// ticket counter advanced while the slot keeps seq == 0.
	auto *mutable_pipe =
		const_cast<bpftime::bpftime_trace_pipe *>(fixture.pipe());
	const uint64_t dead_ticket =
		mutable_pipe->write_seq.fetch_add(1,
						  std::memory_order_relaxed) +
		1;
	REQUIRE(dead_ticket == 4);
	bpftime_trace_printk(reinterpret_cast<uint64_t>(fmt), sizeof(fmt), 5,
			     0, 0);
	REQUIRE(fixture.drain() == "m1\nm2\nm3\nm5\n");
}

TEST_CASE("concurrent publishers deliver every message to the trace pipe",
	  "[helpers][trace_printk]")
{
	trace_pipe_fixture fixture;
	constexpr int threads_n = 4;
	constexpr int per_thread = 10;
	static_assert(threads_n * per_thread <
			      bpftime::bpftime_trace_pipe::TRACE_PIPE_SLOTS,
		      "the workload must fit the ring without overwriting");
	std::vector<std::thread> writers;
	static constexpr const char fmt[] = "t%d-m%d\n";
	for (int t = 0; t < threads_n; ++t) {
		writers.emplace_back([t] {
			for (int j = 0; j < per_thread; ++j)
				bpftime_trace_printk(
					reinterpret_cast<uint64_t>(fmt),
					sizeof(fmt), t, j, 0);
		});
	}
	for (auto &w : writers)
		w.join();
	const std::vector<std::string> lines = split_lines(fixture.drain());
	REQUIRE(lines.size() == threads_n * per_thread);
	std::set<std::string> unique(lines.begin(), lines.end());
	REQUIRE(unique.size() == threads_n * per_thread);
	for (int t = 0; t < threads_n; ++t)
		for (int j = 0; j < per_thread; ++j)
			REQUIRE(unique.count("t" + std::to_string(t) + "-m" +
					     std::to_string(j)) == 1);
}

#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include <cerrno>
#include <ebpf_inst.h>
#include <iterator>

extern "C" uint64_t bpftime_snprintf(uint64_t str, uint64_t str_size,
				     uint64_t fmt, uint64_t data,
				     uint64_t data_len);

// bpf_snprintf (helper 165) formats into a caller buffer; programs calling it
// used to be rejected at load time (#1244).
TEST_CASE("bpf_snprintf formats an argument array", "[helpers][trace_printk]")
{
	static const char fmt[] = "%d %s %llx %5u %c";
	static const char name[] = "comm";
	static const uint64_t args[] = { (uint64_t)-7, (uint64_t)name, 0xabcU,
					 42, 'z' };
	static constexpr char expected[] = "-7 comm abc    42 z";
	auto call = [](char *s, uint64_t size, const char *f, const void *data,
		       uint64_t len) {
		return (int64_t)bpftime_snprintf((uint64_t)s, size, (uint64_t)f,
						 (uint64_t)data, len);
	};

	SECTION("a program calling helper 165 loads and runs")
	{
		static char buf[64];
		auto lo = [](const void *p) {
			return (int32_t)(uint32_t)(uintptr_t)p;
		};
		auto hi = [](const void *p) {
			return (int32_t)(uint32_t)((uintptr_t)p >> 32);
		};
		const ebpf_inst insns[] = {
			{ EBPF_OP_LDDW, 1, 0, 0, lo(buf) },
			{ 0, 0, 0, 0, hi(buf) },
			{ EBPF_OP_MOV64_IMM, 2, 0, 0, sizeof(buf) },
			{ EBPF_OP_LDDW, 3, 0, 0, lo(fmt) },
			{ 0, 0, 0, 0, hi(fmt) },
			{ EBPF_OP_LDDW, 4, 0, 0, lo(args) },
			{ 0, 0, 0, 0, hi(args) },
			{ EBPF_OP_MOV64_IMM, 5, 0, 0, sizeof(args) },
			{ EBPF_OP_CALL, 0, 0, 0, 165 },
			{ EBPF_OP_EXIT, 0, 0, 0, 0 },
		};
		bpftime::runtime_config config;
		config.set_vm_name(DEFAULT_VM_NAME);
		bpftime::bpftime_prog prog(insns, std::size(insns), "snprintf",
					   std::move(config));
		REQUIRE(bpftime::bpftime_helper_group::
				get_kernel_utils_helper_group()
					.add_helper_group_to_prog(&prog) == 0);
		REQUIRE(prog.bpftime_prog_load(false) == 0);
		uint64_t ret = 0, ctx = 0;
		REQUIRE(prog.bpftime_prog_exec(&ctx, sizeof(ctx), &ret) == 0);
		REQUIRE(std::strcmp(buf, expected) == 0);
		REQUIRE(ret == sizeof(expected));
	}

	SECTION("truncation keeps the full length; bad arguments return -EINVAL")
	{
		char small[8];
		REQUIRE(call(small, sizeof(small), fmt, args, sizeof(args)) ==
			(int64_t)sizeof(expected));
		REQUIRE(std::strcmp(small, "-7 comm") == 0);
		REQUIRE(call(nullptr, 0, fmt, args, sizeof(args)) ==
			(int64_t)sizeof(expected));
		static const uint64_t many[13] = {};
		// data_len not a multiple of 8, over 12 arguments, or no data.
		REQUIRE(call(small, 8, fmt, args, 12) == -EINVAL);
		REQUIRE(call(small, 8, "%d", many, sizeof(many)) == -EINVAL);
		REQUIRE(call(small, 8, "%d", nullptr, 8) == -EINVAL);
		// More conversions than arguments, or ones the kernel rejects.
		REQUIRE(call(small, 8, fmt, args, 32) == -EINVAL);
		REQUIRE(call(small, 8, "%n", args, 8) == -EINVAL);
		REQUIRE(call(small, 8, "%*d", args, 16) == -EINVAL);
		REQUIRE(call(small, 8, "%pK", args, 8) == -EINVAL);
	}
}
