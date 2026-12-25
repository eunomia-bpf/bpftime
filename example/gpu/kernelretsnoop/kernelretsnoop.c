// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <stdio.h>
#include <time.h>
#include <stdint.h>
#include <sys/resource.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include <unistd.h>
#include <stdlib.h>
#define BPFTIME_EXAMPLE_GPU_RINGBUF
#include "./.output/kernelretsnoop.skel.h"
#include "../../common/bpftime_example.h"
#include <inttypes.h>
#include <time.h>
#define warn(...) fprintf(stderr, __VA_ARGS__)

struct data {
	uint64_t block_x, block_y, block_z;
	uint64_t thread_x, thread_y, thread_z;
	uint64_t timestamp;
};

struct state {
	uint64_t count;
	uint64_t nonzero_timestamps;
};

static void poll_callback(const void *data, uint64_t size, void *ctx)
{
	struct state *state = (struct state *)ctx;
	const struct data *event = data;
	/* Keep the per-event "Thread (...)" line: the README and the two-process
	 * CI grep for this contract. The aggregated count/nonzero statistics are
	 * still accumulated and printed from main, so this does not revert the
	 * sampling feature. Flush because stdout is fully buffered to a file and
	 * the process may end on SIGKILL without normal cleanup. */
	printf("Thread (%lu, %lu, %lu) timestamp: %lu\n",
	       event->block_x, event->block_y, event->block_z,
	       event->timestamp);
	fflush(stdout);
	state->count += 1;
	state->nonzero_timestamps += event->timestamp != 0;
}

int main(int argc, char **argv)
{
	struct kernelretsnoop_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD_ATTACH(kernelretsnoop_bpf, skel, err, cleanup);
	bpftime_example_gpu_ringbuf_poll_fn poll_fn =
		bpftime_example_resolve_gpu_ringbuf_poll();
	if (poll_fn == NULL) {
		puts("This example can only be used under bpftime!");
		goto cleanup;
	}
	int mapfd = bpf_map__fd(skel->maps.rb);
	struct state state = {0};
	while (!bpftime_example_exiting) {
		sleep(1);
		err = poll_fn(mapfd, &state, poll_callback);
		if (err < 0) {
			printf("Unable to poll: %d\n", err);
			goto cleanup;
		}
		if (state.count > 0) {
			printf("Total events collected: %lu\n", state.count);
			printf("Nonzero timestamps: %lu\n", state.nonzero_timestamps);
		}
	}
cleanup:
	kernelretsnoop_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
