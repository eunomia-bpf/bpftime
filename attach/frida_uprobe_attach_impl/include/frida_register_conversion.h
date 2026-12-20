/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once
#include <bpftime_pt_regs.h>
#include <frida-gum.h>
#include <string.h>

static inline void
convert_gum_cpu_context_to_pt_regs(const GumCpuContext *context,
				   bpftime_pt_regs *regs)
{
#if defined(__x86_64__) || defined(_M_X64)
	// Gum omits orig_ax and flags. Leave them zero and synthesize Linux
	// __USER_CS / __USER_DS so BPF user-mode checks see privilege level 3.
	*regs = (bpftime_pt_regs){
		.r15 = context->r15,
		.r14 = context->r14,
		.r13 = context->r13,
		.r12 = context->r12,
		.bp = context->rbp,
		.bx = context->rbx,
		.r11 = context->r11,
		.r10 = context->r10,
		.r9 = context->r9,
		.r8 = context->r8,
		.ax = context->rax,
		.cx = context->rcx,
		.dx = context->rdx,
		.si = context->rsi,
		.di = context->rdi,
		.orig_ax = 0,
		.ip = context->rip,
		.cs = 0x33,
		.flags = 0,
		.sp = context->rsp,
		.ss = 0x2b,
	};
#elif defined(__aarch64__) || defined(_M_ARM64)
	memcpy(regs->regs, context->x, sizeof(context->x));
	regs->regs[29] = context->fp;
	regs->regs[30] = context->lr;
	regs->sp = context->sp;
	regs->pc = context->pc;
	// Preserve NZCV but force the low four mode bits to EL0t (user mode).
	regs->pstate = context->nzcv & ~0xfULL;
#elif defined(__arm__) || defined(_M_ARM)
	memcpy(regs->uregs, context->r, sizeof(context->r));
	regs->uregs[8] = context->r8;
	regs->uregs[9] = context->r9;
	regs->uregs[10] = context->r10;
	regs->uregs[11] = context->r11;
	regs->uregs[12] = context->r12;
	regs->uregs[13] = context->sp;
	regs->uregs[14] = context->lr;
	regs->uregs[15] = context->pc;
	regs->uregs[16] = context->cpsr;
	regs->uregs[17] = 0;
#else
#error "Unsupported architecture"
#endif
}
