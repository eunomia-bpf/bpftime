// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include "redis-patch.skel.h"
#include "../../common/bpftime_example.h"

int main(int argc, char **argv)
{
	struct redis_patch_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(redis_patch_bpf, skel, err, cleanup);
	// LIBBPF_OPTS(bpf_uprobe_opts, attach_opts, .func_name = "target_func",
	// 	    .retprobe = false, .attach_mode = PROBE_ATTACH_MODE_PERF);
	// struct bpf_link *attach = bpf_program__attach_uprobe_opts(
	// 	skel->progs.do_uprobe_trace, -1, "example/redis-patch/victim", 0,
	// 	&attach_opts);
	// if (!attach) {
	// 	fprintf(stderr, "Failed to attach BPF skeleton\n");
	// 	err = -1;
	// 	goto cleanup;
	// }
	bpftime_example_wait_exit(1);
cleanup:
	redis_patch_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
