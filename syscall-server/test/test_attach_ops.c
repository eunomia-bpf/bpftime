// SPDX-License-Identifier: MIT
#include "bpftime_attach_ops.h"
#include "bpftime_shm.h"
#include "ebpf_inst.h"
#include <errno.h>
#include <linux/bpf.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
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

static bpftime_attach_ctx *ctx;
static bool checked;
static int tail_fd, sample_fd;
static int gate[2] = { -1, -1 };

extern void bpftime_exec_sample(void *, int, uint64_t, void *, size_t);

static void *execute(void *arg)
{
	struct source *src = arg;
	uint64_t result = 0;
	if (src)
		src->run(src->ctx, NULL, 0, &result);
	else
		bpftime_exec_sample(ctx, sample_fd, 0, NULL, 0);
	// Wake the test even if execution missed the helper.
	shutdown(gate[1], SHUT_WR);
	return NULL;
}

// Hold the worker inside the helper until both processes have tried cleanup.
static bool fork_during_execution(struct source *src)
{
	pthread_t worker;
	if (socketpair(AF_UNIX, SOCK_STREAM, 0, gate))
		return false;
	if (pthread_create(&worker, NULL, execute, src)) {
		close(gate[0]);
		close(gate[1]);
		gate[0] = -1;
		return false;
	}
	char byte;
	bool ok = read(gate[0], &byte, 1) == 1;
	if (!src)
		bpftime_close(sample_fd);
	pid_t child = fork();
	if (!child) {
		int rc = src ? bpftime_attach_ctx_detach_all(ctx) :
			       bpftime_ctx_run(ctx, 2, -1);
		_exit(rc || bpftime_attach_ctx_destroy(ctx));
	}
	int status;
	ok = child > 0 && waitpid(child, &status, 0) == child &&
	     WIFEXITED(status) && WEXITSTATUS(status) == 0 && ok;
	int rc = src ? bpftime_attach_ctx_detach_all(ctx) :
		       bpftime_ctx_run(ctx, 2, -1);
	shutdown(gate[0], SHUT_WR);
	pthread_join(worker, NULL);
	close(gate[0]);
	close(gate[1]);
	gate[0] = -1;
	return ok && rc == -EBUSY && !bpftime_ctx_run(ctx, 2, -1);
}

static int stack(void *self, uint64_t *frames, size_t max_frames)
{
	if (!max_frames || !((struct source *)self)->run)
		return -EINVAL;
	frames[0] = 123;
	return 1;
}

// The source rejects teardown while its callback is in flight.
static uint64_t check_active(uint64_t a, uint64_t b, uint64_t c, uint64_t d,
			     uint64_t e)
{
	if (gate[0] >= 0) {
		char byte;
		if (write(gate[1], "x", 1) == 1)
			return read(gate[1], &byte, 1);
		return 0;
	}
	bpftime_close(tail_fd);
	uint64_t frame = 0;
	checked = bpftime_get_stack(0, (uintptr_t)&frame, sizeof(frame),
				    BPF_F_USER_STACK, 0) == sizeof(frame) &&
		  frame == 123 &&
		  bpftime_ctx_run(ctx, 2, -1) == -EBUSY &&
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
	// Refresh from inside a tail target after closing its descriptor.
	bpftime_map_attr attr = { .type = BPF_MAP_TYPE_PROG_ARRAY, .key_size = 4,
				  .value_size = 4, .max_ents = 1 };
	int array = bpftime_maps_create(-1, "targets", attr);
	int key = 0;
	sample_fd = bpftime_progs_create(-1, prog, 3, "sample", 0);
	tail_fd = bpftime_progs_create(-1, prog, 3, "tail", 0);
	const struct ebpf_inst entry[] = {
		{ .code = EBPF_OP_LDDW, .dst_reg = 2, .src_reg = 1, .imm = array },
		{ 0 },
		{ .code = EBPF_OP_MOV_IMM, .dst_reg = 3 },
		{ .code = EBPF_OP_CALL, .imm = BPF_FUNC_tail_call },
		{ .code = EBPF_OP_EXIT },
	};
	ok = ok && sample_fd >= 0 && tail_fd >= 0 &&
	     !bpftime_map_update_elem(array, &key, &tail_fd, 0) &&
	     !bpftime_ctx_run(ctx, 2, -1);
	// Publish a link after the first scan, then reload it on a full scan.
	struct bpf_link_create_args link = {
		.prog_fd = bpftime_progs_create(-1, entry, 5, "cookie", 0),
		.target_fd =
			bpftime_uprobe_create(-1, -1, "tick", 12, false, 0),
		.attach_type = BPFTIME_BPF_PERF_EVENT_ATTACH_TYPE,
		.perf_event.bpf_cookie = 42,
	};
	uint64_t result = 0;
	ok = ok && bpftime_link_create(-1, &link) >= 0 &&
	     !bpftime_attach_ctx_attach_uninstantiated(ctx) && src.run;
	if (ok) {
		bool sample = fork_during_execution(NULL);
		bool link_run = fork_during_execution(&src);
		if (!sample || !link_run)
			fprintf(stderr, "fork cleanup: sample=%d link=%d\n",
				sample, link_run);
		ok = sample && link_run;
	}
	src.busy = true;
	ok = ok && bpftime_attach_ctx_destroy_all(ctx) == -EBUSY && !src.freed;
	ok = ok && src.run && !src.run(src.ctx, NULL, 0, &result) &&
	     result == 42 && checked && !bpftime_ctx_run(ctx, 2, -1) &&
	     !bpftime_get_current_thread_cookie(&result);
	src.busy = false;
	ok = ok && !bpftime_attach_ctx_detach_all(ctx) && !src.run && !src.freed &&
	     !bpftime_attach_ctx_destroy_all(ctx) && src.freed == 1 &&
	     !bpftime_attach_ctx_init_from_handlers(ctx, &failures) &&
	     !failures && src.run;
	int err = bpftime_attach_ctx_destroy(ctx);
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	return !(ok && !err && !src.run && src.freed == 2 &&
		 src.destroyed == 1 && other.destroyed == 1);
}
