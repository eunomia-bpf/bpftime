/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "catch2/catch_test_macros.hpp"
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ebpf_inst.h>
#include <iterator>
#include <string>
#include <unistd.h>

extern "C" {
uint64_t bpftime_trace_printk(uint64_t fmt, uint64_t fmt_size, uint64_t p1,
			      uint64_t p2, uint64_t p3);
uint64_t bpftime_trace_vprintk(uint64_t fmt, uint64_t fmt_size, uint64_t data,
			       uint64_t data_len);
}

extern "C" size_t bpftime_rs_trace_read(size_t, void *, size_t) noexcept;
extern "C" uint32_t bpftime_rs_trace_dropped() noexcept;

static std::string read_trace()
{
    std::string result;
    for (size_t slot = 0; slot < 64; ++slot) {
        char record[256];
        auto length = bpftime_rs_trace_read(slot, record, sizeof(record));
        result.append(record, length);
    }
    return result;
}

// Run fn with stdout redirected into a pipe and return what it printed.
// Keep fn free of Catch2 assertions: success reporters (-s/--success) would
// otherwise write into the captured pipe.
template <typename F> static std::string capture_stdout(F &&fn)
{
	int saved_stdout = dup(STDOUT_FILENO);
	REQUIRE(saved_stdout >= 0);
	// Flush buffered framework output so it cannot leak into the capture.
	fflush(stdout);
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	int redirect_rc = dup2(pipefd[1], STDOUT_FILENO);
	close(pipefd[1]);
	if (redirect_rc >= 0) {
		fn();
		fflush(stdout);
	}
	int restore_rc = dup2(saved_stdout, STDOUT_FILENO);
	close(saved_stdout);

	char buf[256] = {};
	size_t off = 0;
	ssize_t n;
	while (off < sizeof(buf) - 1 &&
	       (n = read(pipefd[0], buf + off, sizeof(buf) - 1 - off)) > 0)
		off += static_cast<size_t>(n);
	close(pipefd[0]);

	REQUIRE(redirect_rc >= 0);
	REQUIRE(restore_rc >= 0);
	return std::string(buf, off);
}

// bpf_trace_printk is dispatched by the eBPF VMs as a fixed five-register
// call. On Darwin ARM64 a variadic callee reads its "..." arguments from the
// stack, so a C variadic signature loses p1..p3 (stack garbage). The helper
// must therefore take explicit fixed parameters and print the exact values.
TEST_CASE("bpf_trace_printk forwards explicit register arguments",
	  "[helpers][trace_printk]")
{
	static constexpr const char fmt[] = "p1=%llu p2=%llu p3=%llu\n";
	uint64_t helper_rc = 0;
	auto out = capture_stdout([&] {
		helper_rc = bpftime_trace_printk(
			reinterpret_cast<uint64_t>(fmt), sizeof(fmt),
			1122334455, 2233445566, 3344556677);
	});
	REQUIRE(helper_rc == 0);
	REQUIRE(out.empty());
	REQUIRE(read_trace() == "p1=1122334455 p2=2233445566 p3=3344556677\n");
}

TEST_CASE("trace honors bounded string precision", "[helpers][trace_printk]")
{
	(void)read_trace();
	static constexpr char fmt[] = "%.5s";
	static constexpr char name[] = "abcdefgh";
	REQUIRE(bpftime_trace_printk((uint64_t)fmt, sizeof(fmt),
				     (uint64_t)name, 0, 0) == 0);
	REQUIRE(read_trace() == "abcde");
	static constexpr char dynamic[] = "%.*s";
	REQUIRE((int64_t)bpftime_trace_printk((uint64_t)dynamic,
					      sizeof(dynamic),
					      (uint64_t)name, 0, 0) == -EINVAL);
}

// libbpf's bpf_printk() calls bpf_trace_vprintk (helper 177) when it is given
// more than three arguments; such programs used to fail to load (#1244).
TEST_CASE("bpf_trace_vprintk prints an argument array",
	  "[helpers][trace_printk]")
{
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
		auto out = capture_stdout([&] {
			exec_rc = prog.bpftime_prog_exec(&ctx, sizeof(ctx),
							 &ret);
		});
		REQUIRE(exec_rc == 0);
		REQUIRE(out.empty());
		REQUIRE(read_trace() == expected);
		REQUIRE(ret == sizeof(expected) - 1);
	}

	SECTION("arguments the kernel rejects return -EINVAL")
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
	}
}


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
		static const char precise_fmt[] = "%.5s";
		static const char precise_name[] = "abcdefgh";
		const uint64_t precise_arg = (uint64_t)precise_name;
		char precise[16];
		REQUIRE(call(precise, sizeof(precise), precise_fmt,
			     &precise_arg, sizeof(precise_arg)) == 6);
		REQUIRE(std::strcmp(precise, "abcde") == 0);
		REQUIRE(call(small, 8, "%.*s", args, 8) == -EINVAL);
		REQUIRE(call(small, 8, "%.5d", args, 8) == -EINVAL);
	}
}

TEST_CASE("trace output stays bounded without touching host stdout", "[helpers][trace_printk]")
{
    (void)read_trace();
    const auto dropped = bpftime_rs_trace_dropped();
    static constexpr char fmt[] = "%llu";
    auto out = capture_stdout([&] {
        for (unsigned i = 0; i < 4096; ++i)
            bpftime_trace_printk((uint64_t)fmt, sizeof(fmt), i, 0, 0);
    });
    REQUIRE(out.empty());
    REQUIRE(bpftime_rs_trace_dropped() - dropped == 4096 - 64);
    REQUIRE(read_trace().size() <= 64 * 255);
    REQUIRE(read_trace().empty());
}
