/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef BPFTIME_FRIDA_REGISTER_CONVERSION_H
#define BPFTIME_FRIDA_REGISTER_CONVERSION_H

#include <bpftime_pt_regs.h>
#include <frida-gum.h>

#ifdef __cplusplus
extern "C" {
#endif

void convert_gum_cpu_context_to_pt_regs(const GumCpuContext *context,
					bpftime_pt_regs *regs);

#ifdef __cplusplus
}
#endif
#endif
