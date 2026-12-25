// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2022 Hengqi Chen */
#include <setjmp.h>
#include <linux/limits.h>
#include ".output/usdt_minimal.skel.h"
#include "../../common/bpftime_example.h"

int main(int argc, char **argv)
{
	struct usdt_minimal_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_verbose = true;
	libbpf_set_print(bpftime_example_libbpf_print_fn);

	skel = usdt_minimal_bpf__open();
	if (!skel) {
		fprintf(stderr, "Failed to open BPF skeleton\n");
		return 1;
	}

	err = usdt_minimal_bpf__load(skel);
	if (!skel) {
		fprintf(stderr, "Failed to load BPF skeleton\n");
		return 1;
	}

	skel->links.simple_probe =
		bpf_program__attach_usdt(skel->progs.simple_probe, -1,
					 "./victim", "victim", "probe1", NULL);
	if (!skel->links.simple_probe) {
		err = errno;
		fprintf(stderr,
			"Failed to attach BPF program `usdt_manual_attach`: %d\n",
			err);
		goto cleanup;
	}

	err = bpftime_example_setup_signals_checked(false);
	if (err)
		goto cleanup;

	printf("Successfully started! Please run `sudo cat /sys/kernel/debug/tracing/trace_pipe` "
	       "to see output of the BPF programs.\n");

	while (!bpftime_example_exiting) {
		/* trigger our BPF programs */
		fprintf(stderr, ".");
		sleep(1);
	}

cleanup:
	usdt_minimal_bpf__destroy(skel);
	return -err;
}
