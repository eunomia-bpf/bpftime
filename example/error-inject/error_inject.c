/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "error_inject.skel.h"
#include "attach_override.h"
#include "../common/bpftime_example.h"

int main(int argc, char **argv)
{
	struct error_inject_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(error_inject_bpf, skel, err, cleanup);
	err = bpf_prog_attach_uprobe_with_override(
		bpf_program__fd(skel->progs.do_error_inject_patch), "./victim",
		"target_func");
	if (err) {
		fprintf(stderr, "Failed to attach BPF program\n");
		goto cleanup;
	}
	bpftime_example_wait_exit(1);
cleanup:
	error_inject_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
