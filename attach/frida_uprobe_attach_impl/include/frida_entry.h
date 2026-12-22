// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_attach_ops.h>

#ifdef __cplusplus
extern "C" {
#endif
// Register once, before initialization, with an exclusive attach context.
int bpftime_frida_uprobe_register(bpftime_attach_ctx *ctx);

#ifdef __cplusplus
}
#endif
