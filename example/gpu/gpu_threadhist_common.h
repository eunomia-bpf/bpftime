// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#ifndef BPFTIME_EXAMPLE_GPU_THREADHIST_COMMON_H
#define BPFTIME_EXAMPLE_GPU_THREADHIST_COMMON_H

#include <inttypes.h>
#include "../common/bpftime_example.h"

#define warn(...) fprintf(stderr, __VA_ARGS__)

#define BPFTIME_THREADHIST_MAX_THREADS (1024 * 1024)

/*
 * Modes for printing the call_count map:
 *   0: raw per-thread dump, unchecked lookup (llama-cpp-test, pytorch-test)
 *   1: raw per-thread dump, error-checked lookup (faiss-test)
 *   2: nonzero-only dump + summary, env thread count (threadhist)
 *   3: two-slot scalar dump value(0)/value(1) (threadhist-gpu-kernel-shared-map)
 */
static inline int bpftime_threadhist_print_stat(int fd, uint64_t thread_count,
						int mode)
{
	char ts[16];
	uint32_t key;
	int err = 0;

	bpftime_example_format_timestamp(ts, sizeof(ts));
	if (mode == 2)
		printf("%-9s Final thread-exit histogram\n", ts);
	else
		printf("%-9s\n", ts);

	if (mode == 3) {
		for (key = 0; key <= 1; key++) {
			uint64_t value = 0;
			bpf_map_lookup_elem(fd, &key, &value);
			printf("value(%d)=%lu\n", key, value);
		}
		fflush(stdout);
		return 0;
	}

	key = 0;
	static uint64_t value[BPFTIME_THREADHIST_MAX_THREADS];
	err = bpf_map_lookup_elem(fd, &key, &value);
	if (err && mode == 1) {
		warn("Failed to lookup map element: %d\n", err);
		return err;
	}
	if (err && mode == 2) {
		warn("bpf_map_lookup_elem failed: %d\n", errno);
		return err;
	}
	if (mode == 2) {
		uint64_t nonzero_threads = 0;
		uint64_t total_exit_probes = 0;
		for (uint64_t i = 0; i < thread_count; i++) {
			if (value[i] == 0)
				continue;
			printf("Thread %lu: %lu\n", i, value[i]);
			nonzero_threads++;
			total_exit_probes += value[i];
		}
		printf("Nonzero threads: %lu\n", nonzero_threads);
		printf("Total exit probes: %lu\n", total_exit_probes);
	} else {
		for (uint64_t i = 0; i < thread_count; i++)
			printf("Thread %lu: %lu\n", i, value[i]);
	}

	fflush(stdout);
	return mode == 0 ? 0 : err;
}

#define BPFTIME_THREADHIST_MAIN(mode_val)                                      \
	int main(int argc, char **argv)                                        \
	{                                                                      \
		struct threadhist_bpf *skel;                                   \
		int err;                                                       \
		(void)argc;                                                    \
		(void)argv;                                                    \
		bpftime_example_setup(true, true);                             \
		BPFTIME_EXAMPLE_OPEN_LOAD_ATTACH(threadhist_bpf, skel, err,    \
						 cleanup);                     \
		uint64_t thread_count = 7;                                     \
		if ((mode_val) == 2) {                                         \
			const char *env = getenv("BPFTIME_MAP_GPU_THREAD_COUNT"); \
			thread_count = env ? strtoull(env, NULL, 10) : 1024;   \
			if (thread_count > BPFTIME_THREADHIST_MAX_THREADS) {   \
				fprintf(stderr,                                \
					"BPFTIME_MAP_GPU_THREAD_COUNT exceeds tool capacity\n"); \
				err = -1;                                      \
				goto cleanup;                                  \
			}                                                      \
		}                                                              \
		while (!bpftime_example_exiting) {                             \
			sleep(1);                                              \
			bpftime_threadhist_print_stat(                         \
				bpf_map__fd(skel->maps.call_count),            \
				thread_count, (mode_val));                     \
		}                                                              \
	cleanup:                                                               \
		threadhist_bpf__destroy(skel);                                 \
		return err < 0 ? -err : 0;                                     \
	}

#endif /* BPFTIME_EXAMPLE_GPU_THREADHIST_COMMON_H */
