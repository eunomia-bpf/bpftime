// SPDX-License-Identifier: MIT
#pragma once

#include "bpftime_shm.h"
#include <unistd.h>

// One cooperative event per program. The context owns the callback until detach.
struct bench_event {
	bpftime_attach_run_fn run;
	void *data;
	int prog, event, link;
};

static int bench_attach(void *self, bpftime_attach_run_fn run, void *data,
			const void *arg, int type)
{
	struct bench_event *src = (struct bench_event *)self;
	src->run = run;
	src->data = data;
	return 1;
}

static int bench_detach(void *self, int id)
{
	((struct bench_event *)self)->run = NULL;
	return 0;
}

static int bench_parse(void *self, const char *name, void **out)
{
	*out = self;
	return 0;
}

static void bench_release(void *data) {}

static bool bench_load(bpftime_attach_ctx *ctx, struct bench_event *src,
		       int type, const char *name, const struct ebpf_inst *code,
		       size_t count, int (*walk)(void *, uint64_t *, size_t))
{
	struct bpftime_attach_ops ops = {};
	ops.create_attach_with_ebpf_callback = bench_attach;
	ops.detach_by_id = bench_detach;
	ops.parse_private_data = bench_parse;
	ops.free_private_data = bench_release;
	ops.generate_stack = walk;
	if (bpftime_attach_ctx_register_ops(ctx, &type, 1, &ops, src))
		return false;
	src->prog = bpftime_progs_create(-1, code, count, name, 0);
	src->event = bpftime_add_custom_perf_event(type, name);
	if (src->prog < 0 || src->event < 0)
		return false;
	struct bpf_link_create_args args = {};
	args.prog_fd = src->prog;
	args.target_fd = src->event;
	args.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE;
	src->link = bpftime_link_create(-1, &args);
	return src->link >= 0;
}

static void bench_close(struct bench_event *src)
{
	int fds[] = { src->link, src->event, src->prog };
	for (size_t i = 0; i < 3; ++i) {
		if (fds[i] >= 0) {
			bpftime_close(fds[i]);
			close(fds[i]);
		}
	}
}
