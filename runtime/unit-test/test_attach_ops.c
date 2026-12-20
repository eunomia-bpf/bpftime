// SPDX-License-Identifier: MIT
#include "bpftime_attach_ops.h"
#include "bpftime_shm.h"
#include "ebpf_inst.h"
#include <errno.h>
#include <linux/bpf.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

enum { uprobe = 6, uretprobe = 7 };

struct source {
	bpftime_attach_run_fn run;
	void *ctx;
	bool busy;
	int freed, destroyed;
};

static int parse(void *self, const char *arg, void **out)
{
	*out = self;
	return strcmp(arg, "tick:12") ? -EINVAL : 0;
}

static void release(void *data)
{
	((struct source *)data)->freed++;
}

static int attach(void *self, bpftime_attach_run_fn run, void *ctx,
		  const void *data, int type)
{
	struct source *src = self;
	if (data != src || type != uprobe)
		return -EINVAL;
	src->run = run;
	src->ctx = ctx;
	return 17;
}

static int detach(void *self, int id)
{
	struct source *src = self;
	if (id != 17 || !src->run)
		return -ENOENT;
	if (src->busy)
		return -EBUSY;
	src->run = NULL;
	return 0;
}

static void destroy(void *self)
{
	((struct source *)self)->destroyed++;
}

extern int bpftime_get_current_thread_cookie(uint64_t *);
extern int64_t bpftime_get_stack(uint64_t, uint64_t, uint64_t, uint64_t,
				 uint64_t);
static bpftime_attach_ctx *ctx;
static bool checked;

static int stack(void *self, uint64_t *frames, size_t max_frames)
{
	if (!max_frames || !((struct source *)self)->run)
		return -EINVAL;
	frames[0] = 123;
	return 1;
}

// Run inside a real program with the source ready to detach. The runtime
// must keep the executing program and callback context alive on its own.
static uint64_t check_active(uint64_t a, uint64_t b, uint64_t c, uint64_t d,
			     uint64_t e)
{
	uint64_t frame = 0;
	checked = bpftime_get_stack(0, (uintptr_t)&frame, sizeof(frame),
				    BPF_F_USER_STACK, 0) == sizeof(frame) &&
		  frame == 123 &&
		  bpftime_attach_ctx_detach_all(ctx) == -EBUSY &&
		  bpftime_attach_ctx_destroy(ctx) == -EBUSY;
	return 0;
}

static int helpers(void *self, bpftime_helper_register_fn reg, void *reg_ctx)
{
	return reg(reg_ctx, 109, "check_active", check_active);
}

int main(void)
{
	char name[64];
	snprintf(name, sizeof(name), "bpftime-attach-ops-%ld", (long)getpid());
	if (setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1))
		return 1;
	bpftime_initialize_global_shm(SHM_CREATE_ONLY);
	struct source src = { 0 };
	struct bpftime_attach_ops ops = {
		.create_attach_with_ebpf_callback = attach,
		.detach_by_id = detach,
		.parse_private_data = parse,
		.free_private_data = release,
		.destroy = destroy,
		.register_custom_helpers = helpers,
		.generate_stack = stack,
	};
	const int types[] = { uretprobe, uprobe };
	const struct ebpf_inst prog[] = {
		{ .code = EBPF_OP_CALL, .imm = 109 },
		{ .code = EBPF_OP_CALL, .imm = 174 }, // bpf_get_attach_cookie
		{ .code = EBPF_OP_EXIT },
	};
	ctx = bpftime_attach_ctx_create();
	int failures = -1;
	struct source other = { 0 };
	const int overlap[] = { 42, uprobe };
	ops.runs_in_signal_context = true;
	int ok = bpftime_attach_ctx_register_ops(ctx, types, 2, &ops, &src) ==
		 -ENOTSUP;
	ops.runs_in_signal_context = false;
	ok = ok && !bpftime_attach_ctx_register_ops(ctx, types, 2, &ops, &src);
	ops.register_custom_helpers = NULL;
	ok = ok &&
	     bpftime_attach_ctx_register_ops(ctx, overlap, 2, &ops, &other) ==
		     -EEXIST &&
	     !bpftime_attach_ctx_register_ops(ctx, overlap, 1, &ops, &other) &&
	     !bpftime_attach_ctx_init_from_handlers(ctx, &failures) &&
	     !failures;
	// Publish a link after the first scan, then reload it on a full scan.
	struct bpf_link_create_args link = {
		.prog_fd = bpftime_progs_create(-1, prog, 3, "cookie", 0),
		.target_fd =
			bpftime_uprobe_create(-1, -1, "tick", 12, false, 0),
		.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE,
		.perf_event.bpf_cookie = 42,
	};
	uint64_t result = 0;
	src.busy = true;
	ok = ok && bpftime_link_create(-1, &link) >= 0 &&
	     !bpftime_attach_ctx_attach_uninstantiated(ctx) &&
	     bpftime_attach_ctx_destroy_all(ctx) == -EBUSY && !src.freed;
	src.busy = false;
	ok = ok && src.run && !src.run(src.ctx, NULL, 0, &result) &&
	     result == 42 && checked &&
	     !bpftime_get_current_thread_cookie(&result) &&
	     !bpftime_attach_ctx_detach_all(ctx) && !src.run && !src.freed &&
	     !bpftime_attach_ctx_destroy_all(ctx) && src.freed == 1 &&
	     !bpftime_attach_ctx_init_from_handlers(ctx, &failures) &&
	     !failures && src.run;
	int err = bpftime_attach_ctx_destroy(ctx);
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	return !(ok && !err && !src.run && src.freed == 2 &&
		 src.destroyed == 1 && other.destroyed == 1);
}
