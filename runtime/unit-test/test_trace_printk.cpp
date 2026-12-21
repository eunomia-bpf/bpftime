/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "bpftime_config.hpp"
#include "bpftime_logger.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include "catch2/catch_test_macros.hpp"
#include "unit-test/common_def.hpp"
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <ebpf_inst.h>
#include <iterator>
#include <string>

static std::string read_trace()
{
	LogRecord records[64];
	auto n = bpftime_shm_log_ring_drain(records, std::size(records));
	std::string output;
	for (size_t i = 0; i < n; ++i) {
		const auto &r = records[i];
		if (r.level < 0)
			output.append(reinterpret_cast<const char *>(r.data),
				      r.len);
	}
	return output;
}

template <typename F> static std::string capture_trace(F &&fn)
{
	test_global_shm session("bpftime-trace");
	read_trace(); // Skip startup diagnostics.
	fn();
	return read_trace();
}

TEST_CASE("diagnostics drain as bounded caller-owned records",
	  "[logging][trace_printk]")
{
	test_global_shm session("bpftime-diagnostic");
	read_trace();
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

TEST_CASE("trace records survive overflow and ring reuse",
	  "[helpers][trace_printk]")
{
	test_global_shm session("bpftime-log-ring");
	read_trace(); // Skip startup diagnostics.
	static constexpr char fmt[] = "record=%d\n";
	for (int lap = 0; lap < 2; ++lap) {
		for (int i = 0; i < 1024; ++i)
			bpftime_trace_printk(uintptr_t(fmt), sizeof(fmt), i, 0,
					     0);
		std::string expected;
		for (int i = 0; i < 64; ++i)
			expected += "record=" + std::to_string(i) + "\n";
		REQUIRE(read_trace() == expected);
		REQUIRE(read_trace().empty());
	}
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
	auto out = capture_trace([&] {
		helper_rc = bpftime_trace_printk(
			reinterpret_cast<uint64_t>(fmt), sizeof(fmt),
			1122334455, 2233445566, 3344556677);
	});
	REQUIRE(helper_rc == 0);
	REQUIRE(out == "p1=1122334455 p2=2233445566 p3=3344556677\n");
	static constexpr char strings[] = "%.3s:%s!";
	out = capture_trace([&] {
		errno = EPERM;
		helper_rc = bpftime_trace_printk(uintptr_t(strings),
						 sizeof(strings),
						 uintptr_t("comm"), 1, 0);
		CHECK(errno == EPERM);
	});
	REQUIRE(helper_rc == 0);
	REQUIRE(out == "com:!");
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
		auto out = capture_trace([&] {
			exec_rc = prog.bpftime_prog_exec(&ctx, sizeof(ctx),
							 &ret);
		});
		REQUIRE(exec_rc == 0);
		REQUIRE(out == expected);
		REQUIRE(ret == sizeof(expected) - 1);
	}

	SECTION("typed registers, prefixes and bounded padding")
	{
		static const char f[] = "%+06i %#06x %#.4o %#zX %ld %p %-.3s!";
		const uint64_t values[] = { 0xffffffff, 0xab, 9, UINT64_MAX,
					    1ULL << 63, 0x42, uintptr_t(name) };
		auto out = capture_trace([&] {
			bpftime_trace_vprintk(uintptr_t(f), sizeof(f),
					      uintptr_t(values), sizeof(values));
		});
		REQUIRE(out == "-00001 0x00ab 0011 0XFFFFFFFFFFFFFFFF "
			       "-9223372036854775808 0x42 com!");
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
		for (auto f : { "%1$d", "%.*s", "%257d", "%.257s", "%#u",
				"%ls", "%99999999999999999x" })
			REQUIRE(call(f, strlen(f) + 1, args, 8) == -EINVAL);
		REQUIRE(call(unterminated, sizeof(unterminated), args, 8) ==
			-EINVAL);
	}
}

#include "bpftime_config.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_prog.hpp"
#include <cerrno>
#include <ebpf_inst.h>
#include <iterator>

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

	SECTION("octal, alternate hex and full-width size arguments")
	{
		char buf[32];
		const uint64_t values[] = { 15, 42, 1ULL << 32 };
		constexpr char text[] = "17 0x2a 4294967296";
		REQUIRE(call(buf, sizeof(buf), "%o %#x %zu", values,
			     sizeof(values)) == (int64_t)sizeof(text));
		REQUIRE(std::strcmp(buf, text) == 0);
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
		REQUIRE(call(small, 8, "%ls", args, 8) == -EINVAL);
		REQUIRE(call(small, 8, "%% %04llX", args + 2, 8) == 7);
		REQUIRE(std::strcmp(small, "% 0ABC") == 0);
		REQUIRE(call(small, 8, "%d", (void *)UINTPTR_MAX, 8) ==
			-EINVAL);
	}
}
