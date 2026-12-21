/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#pragma once
#include "base_attach_impl.hpp"
#include "bpftime_pt_regs.h"
#include <variant>

namespace bpftime::attach
{
constexpr int ATTACH_UPROBE = 6, ATTACH_URETPROBE = 7;
constexpr int ATTACH_UPROBE_OVERRIDE = 1008, ATTACH_UREPLACE = 1009;
constexpr int BPF_FUNC_get_func_arg = 183, BPF_FUNC_get_func_ret = 184,
	      BPF_FUNC_get_retval = 186;

using uprobe_callback = std::function<void(const pt_regs &)>;
using uretprobe_callback = uprobe_callback;
using uprobe_override_callback = uprobe_callback;
struct ebpf_callback_args {
	ebpf_run_callback ebpf_cb;
	int attach_type;
};
} // namespace bpftime::attach
