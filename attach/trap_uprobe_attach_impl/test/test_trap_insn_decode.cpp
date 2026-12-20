#include "trap_test_common.hpp"
#include <trap_uprobe_attach_impl.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <functional>

using namespace bpftime;
using namespace bpftime::attach::trap;
using bpftime::attach::frida_callback;

extern "C" uint64_t g_trap_global;
extern "C" uint64_t *__trap_rv_auipc_first();
extern "C" uint64_t __trap_rv_jal_first(uint64_t);
extern "C" uint64_t __trap_rv_beqz_first(uint64_t);
extern "C" uint64_t __trap_rv_bge_first(uint64_t, uint64_t);
extern "C" uint64_t __trap_rv_cj_first(uint64_t);
extern "C" uint64_t __trap_rv_cbnez_first(uint64_t);
extern "C" uint64_t __trap_rv_cjr_first(uint64_t, uint64_t (*)(uint64_t));
extern "C" uint64_t __trap_rv_jalr_first(uint64_t, uint64_t (*)(uint64_t));
extern "C" void __trap_rv_ebreak_first();
extern "C" void __trap_rv_cebreak_first();
extern "C" uint64_t __trap_rv_misaligned4(uint64_t);

extern "C" TRAP_TEST_TARGET uint64_t __trap_call_helper(uint64_t a)
{
	asm("");
	return a + 1000;
}
// A 4-byte instruction at address 2 (mod 4): the exact precondition of the
// three-phase write (c.ebreak staging) in write_code.
asm(".option push\n"
    ".option rvc\n"
    ".balign 4\n"
    ".globl __trap_rv_misaligned4\n"
    ".type __trap_rv_misaligned4, @function\n"
    "__trap_rv_misaligned4:\n"
    "	c.nop\n"
    ".option norvc\n"
    "	beq a0, x0, 1f\n"
    ".option rvc\n"
    "	li a0, 1\n"
    "	ret\n"
    "1:	li a0, 2\n"
    "	ret\n"
    ".size __trap_rv_misaligned4, .-__trap_rv_misaligned4\n"
    ".option pop\n");

asm(".data\n"
    ".balign 8\n"
    ".globl g_trap_global\n"
    ".type g_trap_global, @object\n"
    "g_trap_global:\n"
    "	.quad 0x1234\n"
    ".size g_trap_global, 8\n"
    ".text\n"
    ".globl __trap_rv_auipc_first\n"
    ".type __trap_rv_auipc_first, @function\n"
    "__trap_rv_auipc_first:\n"
    "1:	auipc a0, %pcrel_hi(g_trap_global)\n"
    "	addi a0, a0, %pcrel_lo(1b)\n"
    "	ret\n"
    ".size __trap_rv_auipc_first, .-__trap_rv_auipc_first\n"
    ".option push\n"
    ".option norvc\n"
    ".globl __trap_rv_jal_first\n"
    ".type __trap_rv_jal_first, @function\n"
    "__trap_rv_jal_first:\n"
    "	jal x0, 1f\n"
    "	li a0, 0\n"
    "	ret\n"
    "1:	addi a0, a0, 42\n"
    "	ret\n"
    ".size __trap_rv_jal_first, .-__trap_rv_jal_first\n"
    ".globl __trap_rv_beqz_first\n"
    ".type __trap_rv_beqz_first, @function\n"
    "__trap_rv_beqz_first:\n"
    "	beq a0, x0, 1f\n"
    "	li a0, 1\n"
    "	ret\n"
    "1:	li a0, 2\n"
    "	ret\n"
    ".size __trap_rv_beqz_first, .-__trap_rv_beqz_first\n"
    ".globl __trap_rv_bge_first\n"
    ".type __trap_rv_bge_first, @function\n"
    "__trap_rv_bge_first:\n"
    "	bge a0, a1, 1f\n"
    "	li a0, 1\n"
    "	ret\n"
    "1:	li a0, 2\n"
    "	ret\n"
    ".size __trap_rv_bge_first, .-__trap_rv_bge_first\n"
    ".globl __trap_rv_jalr_first\n"
    ".type __trap_rv_jalr_first, @function\n"
    "__trap_rv_jalr_first:\n"
    "	jalr x0, 0(a1)\n"
    ".size __trap_rv_jalr_first, .-__trap_rv_jalr_first\n"
    ".option pop\n"
    ".option push\n"
    ".option rvc\n"
    ".globl __trap_rv_cj_first\n"
    ".type __trap_rv_cj_first, @function\n"
    "__trap_rv_cj_first:\n"
    "	c.j 1f\n"
    "	li a0, 0\n"
    "	ret\n"
    "1:	addi a0, a0, 7\n"
    "	ret\n"
    ".size __trap_rv_cj_first, .-__trap_rv_cj_first\n"
    ".globl __trap_rv_cbnez_first\n"
    ".type __trap_rv_cbnez_first, @function\n"
    "__trap_rv_cbnez_first:\n"
    "	c.bnez a0, 1f\n"
    "	li a0, 1\n"
    "	ret\n"
    "1:	li a0, 2\n"
    "	ret\n"
    ".size __trap_rv_cbnez_first, .-__trap_rv_cbnez_first\n"
    ".globl __trap_rv_cjr_first\n"
    ".type __trap_rv_cjr_first, @function\n"
    "__trap_rv_cjr_first:\n"
    "	c.jr a1\n"
    ".size __trap_rv_cjr_first, .-__trap_rv_cjr_first\n"
    ".globl __trap_rv_cebreak_first\n"
    ".type __trap_rv_cebreak_first, @function\n"
    "__trap_rv_cebreak_first:\n"
    "	c.ebreak\n"
    "	ret\n"
    ".size __trap_rv_cebreak_first, .-__trap_rv_cebreak_first\n"
    ".option pop\n"
    ".globl __trap_rv_ebreak_first\n"
    ".type __trap_rv_ebreak_first, @function\n"
    "__trap_rv_ebreak_first:\n"
    "	ebreak\n"
    "	ret\n"
    ".size __trap_rv_ebreak_first, .-__trap_rv_ebreak_first\n");

TEST_CASE("Trap backend (riscv64): emulated first instructions")
{
	trap_attach_impl man;
	int hits = 0;
	auto cb = [&](const pt_regs &) { hits++; };
	auto arm = [&](void *fn) {
		REQUIRE(man.create_uprobe_at(fn, frida_callback(cb)) >= 0);
	};
	// Each row arms the entry probe, runs its call(s), and gives the
	// cumulative hit count afterwards (a probed function called twice hits
	// twice).
	struct emu_case {
		void *fn;
		std::function<void()> run;
		int hits_after;
	};
	const emu_case cases[] = {
		{ (void *)&__trap_rv_auipc_first,
		  [] { REQUIRE(__trap_rv_auipc_first() == &g_trap_global); },
		  1 },
		{ (void *)&__trap_rv_jal_first,
		  [] { REQUIRE(__trap_rv_jal_first(8) == 50); }, 2 },
		{ (void *)&__trap_rv_beqz_first,
		  [] {
			  REQUIRE(__trap_rv_beqz_first(0) == 2);
			  REQUIRE(__trap_rv_beqz_first(9) == 1);
		  },
		  4 },
		{ (void *)&__trap_rv_bge_first,
		  [] {
			  REQUIRE(__trap_rv_bge_first(5, 5) == 2);
			  REQUIRE(__trap_rv_bge_first(4, 5) == 1);
			  REQUIRE(__trap_rv_bge_first((uint64_t)-1, 5) == 1);
		  },
		  7 },
		{ (void *)&__trap_rv_cj_first,
		  [] { REQUIRE(__trap_rv_cj_first(1) == 8); }, 8 },
		{ (void *)&__trap_rv_cbnez_first,
		  [] {
			  REQUIRE(__trap_rv_cbnez_first(0) == 1);
			  REQUIRE(__trap_rv_cbnez_first(3) == 2);
		  },
		  10 },
	};
	for (const auto &c : cases) {
		arm(c.fn);
		c.run();
		REQUIRE(hits == c.hits_after);
	}
	// Register tail call: the uretprobe still fires on the hijacked return.
	arm((void *)&__trap_rv_cjr_first);
	auto tail_return_cb = [&](const pt_regs &regs) {
		REQUIRE(PT_REGS_RC(&regs) == 1005);
		hits++;
	};
	REQUIRE(man.create_uretprobe_at(
			(void *)&__trap_rv_cjr_first,
			frida_callback(tail_return_cb)) >= 0);
	REQUIRE(__trap_rv_cjr_first(5, __trap_call_helper) == 1005);
	REQUIRE(hits == 12);
	arm((void *)&__trap_rv_jalr_first);
	REQUIRE(__trap_rv_jalr_first(6, __trap_call_helper) == 1006);
	REQUIRE(hits == 13);
}

TEST_CASE("Trap backend (riscv64): refuses existing breakpoints")
{
	REQUIRE(check_probe_target((void *)&__trap_rv_ebreak_first).has_value());
	REQUIRE(check_probe_target((void *)&__trap_rv_cebreak_first)
			.has_value());
	REQUIRE(check_probe_target(nullptr).has_value());
	REQUIRE(check_probe_target((const void *)&__trap_call_helper) ==
		std::nullopt);
}

TEST_CASE("Trap backend (riscv64): three-phase patch on 4-byte insn at "
	   "addr % 4 == 2")
{
	auto *probe = (uint8_t *)__trap_rv_misaligned4 + 2;
	REQUIRE(((uintptr_t)probe % 4) == 2);
	REQUIRE((probe[0] & 3) == 3);
	const auto before = split_write_count();
	trap_attach_impl man;
	int hits = 0;
	auto misaligned_cb = [&](const pt_regs &) { hits++; };
	const int id =
		man.create_uprobe_at(probe, frida_callback(misaligned_cb));
	REQUIRE(id >= 0);
	REQUIRE(split_write_count() == before + 1);
	REQUIRE(__trap_rv_misaligned4(0) == 2);
	REQUIRE(__trap_rv_misaligned4(5) == 1);
	REQUIRE(hits == 2);
	REQUIRE(man.detach_by_id(id) == 0);
	REQUIRE(split_write_count() == before + 2);
	REQUIRE(__trap_rv_misaligned4(0) == 2);
	REQUIRE(hits == 2);
}
