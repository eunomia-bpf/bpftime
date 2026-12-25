// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include "uprobe-override.skel.h"
#include "attach_override.h"
#include "../common/bpftime_example.h"

int main(int argc, char **argv)
{
	struct uprobe_override_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(uprobe_override_bpf, skel, err, cleanup);
	err = bpf_prog_attach_uprobe_with_override(
		bpf_program__fd(skel->progs.do_uprobe_override_patch), "./victim",
		"target_func");
	if (err) {
		fprintf(stderr, "Failed to attach BPF program\n");
		goto cleanup;
	}
	bpftime_example_wait_exit(1);
cleanup:
	uprobe_override_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
