// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#ifndef BPFTIME_EXAMPLE_GPU_CUDA_PROBE_COMMON_H
#define BPFTIME_EXAMPLE_GPU_CUDA_PROBE_COMMON_H

#include <inttypes.h>
#include "../common/bpftime_example.h"

#define warn(...) fprintf(stderr, __VA_ARGS__)

static inline int bpftime_cuda_probe_print_stat(int fd, const char *pid_prefix,
						const char *calls_prefix)
{
	char ts[16];
	uint32_t key, *prev_key = NULL;
	uint64_t value;
	int err = 0;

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
		printf("%spid=%-5" PRIu32 " ", pid_prefix, key);
		printf("%scalls: %" PRIu64 "\n", calls_prefix, value);
		prev_key = &key;
	}
	fflush(stdout);
	return err;
}

#define BPFTIME_CUDA_PROBE_MAIN(pid_prefix, calls_prefix)                      \
	int main(int argc, char **argv)                                        \
	{                                                                      \
		struct cuda_probe_bpf *skel;                                   \
		int err;                                                       \
		(void)argc;                                                    \
		(void)argv;                                                    \
		bpftime_example_setup(true, true);                             \
		BPFTIME_EXAMPLE_OPEN_LOAD_ATTACH(cuda_probe_bpf, skel, err,    \
						 cleanup);                     \
		while (!bpftime_example_exiting) {                             \
			sleep(1);                                              \
			bpftime_cuda_probe_print_stat(                         \
				bpf_map__fd(skel->maps.call_count),            \
				(pid_prefix), (calls_prefix));                 \
		}                                                              \
	cleanup:                                                               \
		cuda_probe_bpf__destroy(skel);                                 \
		return err < 0 ? -err : 0;                                     \
	}

#endif /* BPFTIME_EXAMPLE_GPU_CUDA_PROBE_COMMON_H */
