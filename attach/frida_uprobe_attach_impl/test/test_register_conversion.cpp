#include "catch2/catch_test_macros.hpp"
#include <frida_register_conversion.h>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
TEST_CASE("Frida x86 register conversion reports a user-mode pt_regs")
{
	GumCpuContext context{};
	context.rax = 0x11;
	context.rdi = 0x22;
	context.rip = 0x33;
	context.rsp = 0x44;
	bpftime::pt_regs regs;
	std::memset(&regs, 0xa5, sizeof(regs));
	convert_gum_cpu_context_to_pt_regs(&context, &regs);
	REQUIRE(regs.ax == context.rax);
	REQUIRE(regs.di == context.rdi);
	REQUIRE(regs.ip == context.rip);
	REQUIRE(regs.sp == context.rsp);
	// Gum has no value for these; they stay deterministic, not stack bytes.
	REQUIRE(regs.orig_ax == 0);
	REQUIRE(regs.flags == 0);
	// Linux user selectors make ptregs_is_usermode() succeed.
	REQUIRE(regs.cs == 0x33);
	REQUIRE(regs.ss == 0x2b);
}
#elif defined(__aarch64__) || defined(_M_ARM64)
TEST_CASE("Frida arm64 register conversion reports an EL0t pt_regs")
{
	GumCpuContext context{};
	context.x[0] = 0x11;
	context.lr = 0x22;
	context.sp = 0x33;
	context.pc = 0x44;
	// Supply nonzero mode bits to exercise the EL0t mask.
	context.nzcv = 0xf000000f;
	bpftime::pt_regs regs;
	std::memset(&regs, 0xa5, sizeof(regs));
	convert_gum_cpu_context_to_pt_regs(&context, &regs);
	REQUIRE(regs.regs[0] == context.x[0]);
	REQUIRE(regs.regs[30] == context.lr);
	REQUIRE(regs.sp == context.sp);
	REQUIRE(regs.pc == context.pc);
	REQUIRE((regs.pstate & 0xf0000000ULL) == 0xf0000000ULL);
	REQUIRE((regs.pstate & 0xfULL) == 0);
}
#endif
