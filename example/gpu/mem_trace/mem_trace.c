/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <signal.h>
#include <stdio.h>
#include <time.h>
#include <stdint.h>
#include <sys/resource.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include <unistd.h>
#include <stdlib.h>
#include <errno.h>
#include "mem_trace.skel.h"
#include "../../common/bpftime_example.h"
#include <inttypes.h>

#define warn(...) fprintf(stderr, __VA_ARGS__)

int main(int argc, char **argv)
{
	struct mem_trace_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	// CI redirects stdout/stderr to files; disable buffering so the expected
	// strings are visible without waiting for process exit.
	setvbuf(stdout, NULL, _IONBF, 0);
	setvbuf(stderr, NULL, _IONBF, 0);

	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD_ATTACH(mem_trace_bpf, skel, err, cleanup);

	while (!bpftime_example_exiting) {
		sleep(1);
		uint32_t key = 0;
		uint64_t value = 0;
		int mapfd = bpf_map__fd(skel->maps.counter);
		if (bpf_map_lookup_elem(mapfd, &key, &value) == 0)
			printf("counter[0]=%lu\n", (unsigned long)value);
	}
cleanup:
	mem_trace_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
