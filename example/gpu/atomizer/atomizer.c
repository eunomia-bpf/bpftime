// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include <signal.h>
#include <stdio.h>
#include <time.h>
#include <stdint.h>
#include <sys/resource.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include <unistd.h>
#include <stdlib.h>
#include "./.output/atomizer.skel.h"
#include "../../common/bpftime_example.h"
#include <inttypes.h>
#define warn(...) fprintf(stderr, __VA_ARGS__)

static int setup_partition_maps(struct atomizer_bpf *obj)
{
	int err = 0;
	{
		uint32_t key = 0;
		uint64_t value = 2;
		int fd = bpf_map__fd(obj->maps.partition_num_map);
		err = bpf_map_update_elem(fd, &key, &value, BPF_ANY);
		if (err) {
			warn("bpf_map_update_elem failed: %s\n",
			     strerror(errno));
			return err;
		}
		printf("	partition_num is set to: %" PRIu64 "\n", value);
	}
	{
		uint32_t key = 0;
		uint64_t value = 1;
		int fd = bpf_map__fd(obj->maps.partition_index_map);
		err = bpf_map_update_elem(fd, &key, &value, BPF_ANY);
		if (err) {
			warn("bpf_map_update_elem failed: %s\n",
			     strerror(errno));
			return err;
		}
		printf("	partition_idx is set to: %" PRIu64 "\n", value);
	}
	return err;
}

int main(int argc, char **argv)
{
	struct atomizer_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(atomizer_bpf, skel, err, cleanup);
	setup_partition_maps(skel);
	BPFTIME_EXAMPLE_ATTACH(atomizer_bpf, skel, err, cleanup);
	bpftime_example_wait_exit(1);
cleanup:
	atomizer_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
