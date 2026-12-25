// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include <inttypes.h>
#include "malloc.skel.h"
#include "../common/bpftime_example.h"
#define warn(...) fprintf(stderr, __VA_ARGS__)

static int print_stat(struct malloc_bpf *obj)
{
	char ts[16];
	uint32_t key, *prev_key = NULL;
	uint64_t value;
	int err = 0;
	int fd = bpf_map__fd(obj->maps.libc_malloc_calls_total);

	bpftime_example_format_timestamp(ts, sizeof(ts));
	printf("%-9s\n", ts);

	while (1) {
		err = bpf_map_get_next_key(fd, prev_key, &key);
		if (err) {
			if (errno == ENOENT) {
				err = 0;
				break;
			}
			warn("bpf_map_get_next_key failed: %s\n",
			     strerror(errno));
			return err;
		}
		err = bpf_map_lookup_elem(fd, &key, &value);
		if (err) {
			warn("bpf_map_lookup_elem failed: %s\n",
			     strerror(errno));
			return err;
		}
		printf("	pid=%-5" PRIu32 " ", key);
		printf("	malloc calls: %" PRIu64 "\n", value);
		err = bpf_map_delete_elem(fd, &key);
		if (err) {
			warn("bpf_map_delete_elem failed: %s\n",
			     strerror(errno));
			return err;
		}
		prev_key = &key;
	}
	fflush(stdout);
	return err;
}

int main(int argc, char **argv)
{
	struct malloc_bpf *skel;
	int err;

	(void)argc;
	(void)argv;
	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(malloc_bpf, skel, err, cleanup);
	LIBBPF_OPTS(bpf_uprobe_opts, attach_opts, .func_name = "malloc",
		    .retprobe = false);
	struct bpf_link *attach = bpf_program__attach_uprobe_opts(
		skel->progs.do_count, -1, "libc.so.6", 0, &attach_opts);
	if (!attach) {
		fprintf(stderr, "Failed to attach BPF skeleton\n");
		err = -1;
		goto cleanup;
	}
	while (!bpftime_example_exiting) {
		sleep(1);
		print_stat(skel);
	}
cleanup:
	malloc_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
