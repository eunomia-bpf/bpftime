// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#ifndef BPFTIME_EXAMPLE_GPU_LAUNCHLATE_COMMON_H
#define BPFTIME_EXAMPLE_GPU_LAUNCHLATE_COMMON_H

#include <inttypes.h>
#include "../common/bpftime_example.h"

#define warn(...) fprintf(stderr, __VA_ARGS__)

static inline int bpftime_launchlate_print_histogram(int fd, int queue_fd)
{
	char ts[16];
	uint32_t i;
	uint64_t value;
	int err = 0;
	uint64_t total = 0;

	// Time range labels for each bin
	const char *labels[] = {
		"0-100ns",
		"100ns-1us",
		"1-10us",
		"10-100us",
		"100us-1ms",
		"1-10ms",
		"10-100ms",
		"100ms-1s",
		"1s-10s",
		">10s"
	};

	bpftime_example_format_timestamp(ts, sizeof(ts));

	printf("\n%-9s Launch Latency Distribution:\n", ts);
	printf("%-15s : count    distribution\n", "latency");

	// Read all histogram bins
	for (i = 0; i < 10; i++) {
		err = bpf_map_lookup_elem(fd, &i, &value);
		if (err && errno != ENOENT) {
			warn("bpf_map_lookup_elem failed: %s\n",
			     strerror(errno));
			return err;
		}
		if (!err && value > 0)
			total += value;
	}

	// Print histogram
	for (i = 0; i < 10; i++) {
		value = 0;
		err = bpf_map_lookup_elem(fd, &i, &value);
		if (err && errno != ENOENT) {
			warn("bpf_map_lookup_elem failed: %s\n",
			     strerror(errno));
			return err;
		}

		if (value > 0) {
			printf("%-15s : %-8" PRIu64 " |", labels[i], value);

			// Print histogram bar
			int bar_len = (value * 40) / (total > 0 ? total : 1);
			if (bar_len == 0 && value > 0)
				bar_len = 1;
			for (int j = 0; j < bar_len; j++)
				printf("*");
			printf("\n");
		}
	}

	printf("Total samples: %" PRIu64 "\n", total);
	if (queue_fd >= 0) {
		uint64_t queue_values[4] = {0};
		for (i = 0; i < 4; i++) {
			uint32_t queue_key = i;
			if (bpf_map_lookup_elem(queue_fd, &queue_key,
						&queue_values[i]) != 0) {
				warn("queue_state lookup failed: %s\n",
				     strerror(errno));
				return -1;
			}
		}
		printf("Host launches: %" PRIu64 "\n", queue_values[0]);
		printf("Device entries: %" PRIu64 "\n", queue_values[1]);
		printf("Queue underflows: %" PRIu64 "\n", queue_values[2]);
		printf("Queue overflows: %" PRIu64 "\n", queue_values[3]);
	}
	fflush(stdout);
	return 0;
}

static inline int bpftime_launchlate_calibrate_clock(int clock_offset_fd)
{
	struct timespec ts_mono, ts_real;
	int64_t offset_ns;
	uint32_t key = 0;
	int err;

	/* Calibrate clocks: compute offset between CLOCK_REALTIME and CLOCK_MONOTONIC */
	if (clock_gettime(CLOCK_MONOTONIC, &ts_mono) < 0) {
		fprintf(stderr, "Failed to get CLOCK_MONOTONIC: %s\n",
			strerror(errno));
		return -1;
	}
	if (clock_gettime(CLOCK_REALTIME, &ts_real) < 0) {
		fprintf(stderr, "Failed to get CLOCK_REALTIME: %s\n",
			strerror(errno));
		return -1;
	}

	/* Calculate offset: realtime - monotonic */
	offset_ns = (int64_t)(ts_real.tv_sec * 1000000000ULL + ts_real.tv_nsec) -
		    (int64_t)(ts_mono.tv_sec * 1000000000ULL + ts_mono.tv_nsec);

	printf("Clock calibration: REALTIME - MONOTONIC = %ld ns\n", offset_ns);
	printf("  MONOTONIC: %ld.%09ld\n", ts_mono.tv_sec, ts_mono.tv_nsec);
	printf("  REALTIME:  %ld.%09ld\n", ts_real.tv_sec, ts_real.tv_nsec);

	/* Store offset in BPF map */
	err = bpf_map_update_elem(clock_offset_fd, &key, &offset_ns, BPF_ANY);
	if (err) {
		fprintf(stderr, "Failed to update clock_offset map: %s\n",
			strerror(errno));
		return err;
	}
	return 0;
}

#endif /* BPFTIME_EXAMPLE_GPU_LAUNCHLATE_COMMON_H */
