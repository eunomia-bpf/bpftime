/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once
#include <bpftime_pt_regs.h>
#include <frida-gum.h>

extern "C" __attribute__((visibility("hidden"))) void
convert_gum_cpu_context_to_pt_regs(const GumCpuContext *, bpftime_pt_regs *);
