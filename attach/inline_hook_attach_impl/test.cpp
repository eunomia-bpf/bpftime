// SPDX-License-Identifier: MIT
#include "inline_hook_attach.h"
#include <base_attach_impl.hpp>
#include <bpftime_pt_regs.h>
#include <catch2/catch_test_macros.hpp>
#include <atomic>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>

namespace
{
// A real, aligned live patch window. Keep the whole page quiescent at reclaim.
extern "C" void inline_invoke(void (*)());
extern "C" long inline_nested(long);
extern "C" long inline_sum(long, long, long, long, long, long);
asm(".pushsection .text.inline_sum,\"ax\"\n"
    ".balign 65536\n.global inline_sum\n.type inline_sum,%function\ninline_sum:\n"
#ifdef __x86_64__
    ".byte 0x48,0x8d,0xa4,0x24,0,0,0,0\n"
    "mov %rdi,%rax\nadd %rsi,%rax\nadd %rdx,%rax\n"
    "add %rcx,%rax\nadd %r8,%rax\nadd %r9,%rax\nret\n"
#else
    "nop\nadd x0,x0,x1\nadd x0,x0,x2\nadd x0,x0,x3\n"
    "add x0,x0,x4\nadd x0,x0,x5\nret\n"
#endif
    ".size inline_sum,.-inline_sum\n"
    ".balign 16\n.global inline_nested\n.type inline_nested,%function\ninline_nested:\n"
#ifdef __x86_64__
    ".byte 0x48,0x8d,0xa4,0x24,0,0,0,0\n"
    "dec %rdi\njz 1f\nsub $8,%rsp\ncall inline_nested\nadd $8,%rsp\n"
    "inc %rax\nret\n1: mov $1,%eax\nret\n"
#else
    "nop\nsubs x0,x0,#1\nb.eq 1f\nstr x30,[sp,#-16]!\n"
    "bl inline_nested\nldr x30,[sp],#16\n1: add x0,x0,#1\nret\n"
#endif
    ".size inline_nested,.-inline_nested\n"
    ".balign 16\n.global inline_invoke\n.type inline_invoke,%function\n"
    "inline_invoke:\n.cfi_startproc\n"
#ifdef __x86_64__
    ".byte 0x48,0x8d,0xa4,0x24,0,0,0,0\n"
    "sub $8,%rsp\n.cfi_adjust_cfa_offset 8\ncall *%rdi\n"
    "add $8,%rsp\n.cfi_adjust_cfa_offset -8\nret\n"
#else
    "nop\nstr x30,[sp,#-16]!\n.cfi_adjust_cfa_offset 16\n"
    ".cfi_offset x30,-16\nblr x0\nldr x30,[sp],#16\n"
    ".cfi_adjust_cfa_offset -16\n.cfi_restore x30\nret\n"
#endif
    ".cfi_endproc\n.size inline_invoke,.-inline_invoke\n"
    ".balign 65536\n.popsection");

long call()
{
	return inline_sum(1, 2, 3, 4, 5, 6);
}

struct Probe {
	int calls{};
	bpftime_pt_regs regs{};
	bool override_zero{};
	std::atomic<bool> hold{}, entered{};

	static int run(void *ctx, void *mem, size_t n, uint64_t *ret) noexcept
	{
		auto &p = *static_cast<Probe *>(ctx);
		if (n != sizeof(p.regs))
			return -EINVAL;
		p.regs = *static_cast<bpftime_pt_regs *>(mem);
		++p.calls;
		p.entered = true;
		while (p.hold)
			std::this_thread::yield();
		if (p.override_zero)
			bpftime_override_return(0, 0);
		*ret = 42;
		return 0;
	}
};
} // namespace

TEST_CASE("inline probes share a live site and quiesce before releasing data")
{
	auto ops = bpftime_inline_hook_ops();
	void *pc = nullptr;
	REQUIRE(ops->parse_private_data(nullptr, ":inline_sum", &pc) == 0);
	REQUIRE(pc == reinterpret_cast<void *>(inline_sum));
	auto attach = [&](Probe &p, int type) {
		int id = ops->create_attach_with_ebpf_callback(
			nullptr, Probe::run, &p, pc, type);
		REQUIRE(id > 0);
		return id;
	};
	auto detach = [&](int id) {
		REQUIRE(ops->detach_by_id(nullptr, id) == 0);
	};
	Probe a, b, leave, filter, replace;
	int first = attach(a, 6), second = attach(b, 6),
	    last = attach(leave, 7);
	errno = EDOM;
	long value = call();
	int error = errno;
	REQUIRE(value == 21);
	CHECK(error == EDOM);
	CHECK(a.calls == 1);
	CHECK(b.calls == 1);
	CHECK(leave.calls == 1);
	CHECK(PT_REGS_PARM1(&a.regs) == 1);
	CHECK(PT_REGS_PARM2(&a.regs) == 2);
	CHECK(PT_REGS_PARM3(&a.regs) == 3);
	CHECK(PT_REGS_PARM4(&a.regs) == 4);
	CHECK(PT_REGS_PARM5(&a.regs) == 5);
	CHECK(PT_REGS_PARM6(&a.regs) == 6);
	CHECK(PT_REGS_RC(&leave.regs) == 21);
#ifdef __x86_64__
	CHECK(a.regs.cs == 0x33);
	CHECK(a.regs.ss == 0x2b);
	CHECK(a.regs.ip == reinterpret_cast<uintptr_t>(pc));
#else
	CHECK((a.regs.pstate & 0xf) == 0);
	CHECK(a.regs.pc == reinterpret_cast<uintptr_t>(pc));
#endif
	CHECK(a.regs.sp == leave.regs.sp);
	detach(first);
	detach(last);
	int conditional = attach(filter, 1008);
	CHECK(call() == 21);
	filter.override_zero = true;
	CHECK(call() == 0);
	CHECK(a.calls == 1);
	CHECK(b.calls == 3);
	detach(conditional);
	detach(second);
	CHECK(call() == 21);
	int replacement = attach(replace, 1009);
	CHECK(call() == 42);
	detach(replacement);

	Probe busy;
	busy.hold = true;
	int id = attach(busy, 6);
	std::atomic<bool> done{};
	std::thread worker([&] {
		call();
		done = true;
	});
	while (!busy.entered && !done)
		std::this_thread::yield();
	int rc = ops->detach_by_id(nullptr, id);
	busy.hold = false;
	worker.join();
	CHECK(rc == -EBUSY);
	detach(id);
	REQUIRE(ops->create_attach_with_ebpf_callback(&a, Probe::run, &a, pc,
						      6) > 0);
	int other = attach(b, 6);
	ops->destroy(&a);
	CHECK(call() == 21);
	CHECK(a.calls == 1);
	CHECK(b.calls == 4);
	detach(other);
	CHECK(bpftime_inline_hook_reclaim_quiescent() == 0);
	CHECK(call() == 21);
	CHECK(busy.calls == 1);
	ops->free_private_data(pc);
}

TEST_CASE("entry-only probes preserve exceptions and nonlocal jumps")
{
	auto ops = bpftime_inline_hook_ops();
	auto pc = reinterpret_cast<void *>(inline_invoke);
	Probe entry, leave;
	int id = ops->create_attach_with_ebpf_callback(nullptr, Probe::run,
						       &entry, pc, 6);
	REQUIRE(id > 0);
	// Keep the counters outside the frame restored by longjmp.
	auto check_exits = [] {
		CHECK_THROWS_AS(inline_invoke([] { throw 42; }), int);
		static std::jmp_buf env;
		if (setjmp(env) == 0) {
			inline_invoke([] { std::longjmp(env, 1); });
			FAIL("longjmp returned");
		}
	};
	check_exits();
	CHECK(entry.calls == 2);

	int ret = ops->create_attach_with_ebpf_callback(nullptr, Probe::run,
							&leave, pc, 7);
	REQUIRE(ret > 0);
	inline_invoke([] {});
	CHECK(leave.calls == 1);
	REQUIRE(ops->detach_by_id(nullptr, ret) == 0);
	check_exits();
	CHECK(entry.calls == 5);
	CHECK(leave.calls == 1);
	REQUIRE(ops->detach_by_id(nullptr, id) == 0);
	CHECK(bpftime_inline_hook_reclaim_quiescent() == 0);
}

TEST_CASE("inline callbacks reuse slots after self-destruction")
{
	auto ops = bpftime_inline_hook_ops();
	auto pc = reinterpret_cast<void *>(inline_sum);
	int calls = 0;
	auto remove_self = [](void *ctx, void *, size_t, uint64_t *) noexcept {
		++*static_cast<int *>(ctx);
		bpftime_inline_hook_ops()->destroy(ctx);
		return 0;
	};
	// Fill the link table twice without reclaiming the live patch.
	for (int i = 0; i < 2048; ++i) {
		CAPTURE(i);
		REQUIRE(ops->create_attach_with_ebpf_callback(
				&calls, remove_self, &calls, pc, 6) > 0);
		REQUIRE(call() == 21);
		REQUIRE(calls == i + 1);
	}
	CHECK(bpftime_inline_hook_reclaim_quiescent() == 0);
}

TEST_CASE("inline detach-all visits later sites while a reader is busy")
{
	auto ops = bpftime_inline_hook_ops();
	auto pc = reinterpret_cast<void *>(inline_nested);
	unsigned char original[8];
	std::memcpy(original, pc, sizeof(original));
	Probe busy, entry, leave, other;
	auto during_call = [](void *ctx, void *mem, size_t size,
			      uint64_t *ret) noexcept {
		bpftime_inline_hook_ops()->destroy(ctx);
		return Probe::run(ctx, mem, size, ret);
	};
	auto sum = reinterpret_cast<void *>(inline_sum);
	REQUIRE(ops->create_attach_with_ebpf_callback(&busy, during_call, &busy,
						      sum, 6) > 0);
	REQUIRE(ops->create_attach_with_ebpf_callback(&busy, Probe::run, &entry,
						      pc, 6) > 0);
	REQUIRE(ops->create_attach_with_ebpf_callback(&busy, Probe::run, &leave,
						      pc, 7) > 0);
	int keep = ops->create_attach_with_ebpf_callback(&other, Probe::run,
							 &other, sum, 6);
	REQUIRE(keep > 0);
	CHECK(call() == 21);
	CHECK(call() == 21);
	CHECK(other.calls == 2);
	CHECK(busy.calls == 1);
	CHECK(inline_nested(2) == 2);
	CHECK(entry.calls == 0);
	CHECK(leave.calls == 0);
	// The first site is still attached. Restore the later one anyway.
	CHECK(bpftime_inline_hook_reclaim_quiescent() == -EBUSY);
	CHECK(std::memcmp(original, pc, sizeof(original)) == 0);
	REQUIRE(ops->detach_by_id(&other, keep) == 0);
	CHECK(bpftime_inline_hook_reclaim_quiescent() == 0);
}

TEST_CASE("inline probes accept self and numeric map_files paths")
{
	auto ops = bpftime_inline_hook_ops();
	auto pc = reinterpret_cast<uintptr_t>(inline_sum);
	std::ifstream maps("/proc/self/maps");
	std::string line, range;
	while (std::getline(maps, line)) {
		unsigned long lo, hi;
		if (std::sscanf(line.c_str(), "%lx-%lx", &lo, &hi) == 2 &&
		    lo <= pc && pc < hi) {
			range = line.substr(0, line.find(' '));
			break;
		}
	}
	REQUIRE_FALSE(range.empty());
	for (auto pid : { std::string("self"), std::to_string(getpid()) }) {
		auto module = "/proc/" + pid + "/map_files/" + range;
		CHECK(ops->is_module_mapped(nullptr, module.c_str()));
		void *addr = nullptr;
		REQUIRE(ops->parse_private_data(
				nullptr, (module + ":inline_sum").c_str(),
				&addr) == 0);
		CHECK(addr == reinterpret_cast<void *>(inline_sum));
	}
}

TEST_CASE("inline probes can append and fork while another thread is reading")
{
	auto ops = bpftime_inline_hook_ops();
	auto pc = reinterpret_cast<void *>(inline_sum);
	Probe a, b;
	a.hold = true;
	int first = ops->create_attach_with_ebpf_callback(&a, Probe::run, &a,
							  pc, 6);
	REQUIRE(first > 0);
	std::atomic<bool> done{};
	std::thread worker([&] {
		call();
		done = true;
	});
	while (!a.entered && !done)
		std::this_thread::yield();
	int second = ops->create_attach_with_ebpf_callback(&b, Probe::run, &b,
							   pc, 6);
	pid_t child = fork();
	if (child == 0) {
		alarm(5);
		int rc = ops->detach_by_id(&a, first);
		ops->destroy(&b);
		_exit(rc == 0 && call() == 21 && b.calls == 0 ? 0 : 1);
	}
	int status = 0;
	pid_t waited = child > 0 ? waitpid(child, &status, 0) : -1;
	int busy = ops->detach_by_id(&a, first);
	a.hold = false;
	worker.join();
	CHECK(a.entered.load());
	CHECK(child > 0);
	CHECK(waited == child);
	CHECK(WIFEXITED(status));
	CHECK(WEXITSTATUS(status) == 0);
	CHECK(busy == -EBUSY);
	CHECK(second > 0);
	CHECK(b.calls == 0);
	CHECK(call() == 21);
	CHECK(a.calls == 2);
	CHECK(b.calls == 1);
	CHECK(ops->detach_by_id(&a, first) == 0);
	CHECK(ops->detach_by_id(&b, second) == 0);
	CHECK(bpftime_inline_hook_reclaim_quiescent() == 0);
}

TEST_CASE("inline return probes retain all 64 nested frames")
{
	auto ops = bpftime_inline_hook_ops();
	Probe leave;
	int id = ops->create_attach_with_ebpf_callback(
		nullptr, Probe::run, &leave,
		reinterpret_cast<void *>(inline_nested), 7);
	REQUIRE(id > 0);
	CHECK(inline_nested(64) == 64);
	CHECK(leave.calls == 64);
	CHECK(PT_REGS_RC(&leave.regs) == 64);
	CHECK(ops->detach_by_id(nullptr, id) == 0);
	CHECK(bpftime_inline_hook_reclaim_quiescent() == 0);
}
