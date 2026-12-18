#include <inttypes.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include "timing-dist.skel.h"

struct summary_t { uint64_t min, max, sum, count; };

static volatile sig_atomic_t exiting;
static void sig_handler(int sig) { (void)sig; exiting = 1; }

static void print_report(struct timing_dist_bpf *skel)
{
	int hist_fd = bpf_map__fd(skel->maps.timing_dist);
	int sum_fd = bpf_map__fd(skel->maps.summary_map);
	uint32_t key = 0;
	struct summary_t s;

	printf("\n--- Timing Distribution ---\nlog2(nanoseconds):\n");
	for (uint32_t i = 0; i < 64; i++) {
		uint64_t cnt = 0;
		if (bpf_map_lookup_elem(hist_fd, &i, &cnt) != 0) {
			perror("bpf_map_lookup_elem");
			return;
		}
		if (cnt > 0 && i == 63)
			printf("  [%" PRIu64 ", ...): %" PRIu64 "\n", (uint64_t)1 << i, cnt);
		else if (cnt > 0)
			printf("  [%" PRIu64 ", %" PRIu64 "): %" PRIu64 "\n",
			       (uint64_t)1 << i, (uint64_t)1 << (i + 1), cnt);
	}
	if (bpf_map_lookup_elem(sum_fd, &key, &s) != 0) {
		perror("bpf_map_lookup_elem");
		return;
	}
	if (!s.count)
		printf("Summary:\n  No timed_work_kernel thread has finished yet\n");
	else
		printf("Summary:\n  Min: %" PRIu64 " ns\n  Max: %" PRIu64 " ns\n"
		       "  Avg: %" PRIu64 " ns\n  Total threads: %" PRIu64 "\n",
		       s.min, s.max, s.sum / s.count, s.count);
}

int main(void)
{
	struct timing_dist_bpf *skel;
	struct summary_t init = { .min = UINT64_MAX };
	uint32_t key = 0;
	int err = 1;

	setvbuf(stdout, NULL, _IOLBF, 0);
	signal(SIGINT, sig_handler);
	signal(SIGTERM, sig_handler);

	skel = timing_dist_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "Failed to open and load BPF skeleton\n");
		return 1;
	}
	if (bpf_map_update_elem(bpf_map__fd(skel->maps.summary_map), &key, &init, BPF_ANY)) {
		perror("Failed to initialize summary map");
		goto cleanup;
	}
	if (timing_dist_bpf__attach(skel)) {
		fprintf(stderr, "Failed to attach BPF skeleton\n");
		goto cleanup;
	}

	err = 0;
	printf("Tracing timed_work_kernel; run ./timed_work_kernel in another terminal.\n");
	while (!exiting) {
		sleep(2);
		print_report(skel);
	}

cleanup:
	timing_dist_bpf__destroy(skel);
	return err;
}
