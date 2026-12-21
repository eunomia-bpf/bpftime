// SPDX-License-Identifier: MIT
#pragma once
#include <bpftime_attach_ops.h>
#ifdef __cplusplus
extern "C" {
#endif
const struct bpftime_attach_ops *bpftime_inline_hook_ops(void);
int bpftime_inline_hook_register(bpftime_attach_ctx *ctx);
// After all links detach, exclude execution of every affected page and
// pending return stub before restoring the original instructions.
int bpftime_inline_hook_reclaim_quiescent(void);
#ifdef __cplusplus
}
#endif
