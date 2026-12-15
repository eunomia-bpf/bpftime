// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Loads a kprobe on do_unlinkat and a uprobe on libc malloc that share one
 * hash map and one perf event array, then prints both counters and both
 * record counts per pid every second. */
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include "mixed.skel.h"

static volatile bool exiting;

/* Perf records received per pid, indexed by probe kind (0 kernel, 1 user). */
static struct {
	uint32_t pid;
	uint64_t n[2];
} records[1024];
static int nrecords;

struct event {
	uint32_t pid;
	uint32_t kind;
};

static void handle_event(void *ctx, int cpu, void *data, uint32_t size)
{
	const struct event *e = data;
	int i;

	if (size < sizeof(*e) || e->kind > 1)
		return;
	for (i = 0; i < nrecords && records[i].pid != e->pid; i++)
		;
	if (i == nrecords) {
		if (nrecords == 1024)
			return;
		records[nrecords++].pid = e->pid;
	}
	records[i].n[e->kind]++;
}

static uint64_t records_of(uint32_t pid, int kind)
{
	for (int i = 0; i < nrecords; i++)
		if (records[i].pid == pid)
			return records[i].n[kind];
	return 0;
}

static void sig_handler(int sig)
{
	exiting = true;
}

/* Prints "pid=P kernel unlinks: N user mallocs: M kernel records: A
 * user records: B" for every pid in the counts map. */
static void print_counts(int fd)
{
	uint64_t key, next, value, pids[1024];
	uint64_t *prev = NULL;
	int n = 0;

	while (n < 1024 && bpf_map_get_next_key(fd, prev, &next) == 0) {
		uint32_t pid = (uint32_t)next;
		int i;

		for (i = 0; i < n && pids[i] != pid; i++)
			;
		if (i == n)
			pids[n++] = pid;
		key = next;
		prev = &key;
	}
	for (int i = 0; i < n; i++) {
		uint64_t k = pids[i], u = (1ULL << 32) | pids[i];
		uint64_t kernel = 0, user = 0;

		if (bpf_map_lookup_elem(fd, &k, &value) == 0)
			kernel = value;
		if (bpf_map_lookup_elem(fd, &u, &value) == 0)
			user = value;
		printf("pid=%" PRIu64 " kernel unlinks: %" PRIu64
		       " user mallocs: %" PRIu64 " kernel records: %" PRIu64
		       " user records: %" PRIu64 "\n",
		       pids[i], kernel, user, records_of(pids[i], 0),
		       records_of(pids[i], 1));
	}
	fflush(stdout);
}

int main(int argc, char **argv)
{
	struct mixed_bpf *skel;
	struct perf_buffer *pb = NULL;
	time_t last = time(NULL);
	int err = 1;

	signal(SIGINT, sig_handler);
	signal(SIGTERM, sig_handler);

	skel = mixed_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "failed to open and load the BPF object\n");
		return 1;
	}
	skel->links.count_unlink =
		bpf_program__attach(skel->progs.count_unlink);
	if (!skel->links.count_unlink) {
		fprintf(stderr, "failed to attach the kprobe: %s\n",
			strerror(errno));
		goto cleanup;
	}
	LIBBPF_OPTS(bpf_uprobe_opts, uprobe_opts, .func_name = "malloc");
	skel->links.count_malloc = bpf_program__attach_uprobe_opts(
		skel->progs.count_malloc, -1, "libc.so.6", 0, &uprobe_opts);
	if (!skel->links.count_malloc) {
		fprintf(stderr, "failed to attach the uprobe: %s\n",
			strerror(errno));
		goto cleanup;
	}
	pb = perf_buffer__new(bpf_map__fd(skel->maps.events), 8, handle_event,
			      NULL, NULL, NULL);
	if (!pb) {
		fprintf(stderr, "failed to open the perf buffer: %s\n",
			strerror(errno));
		goto cleanup;
	}
	printf("attached\n");
	fflush(stdout);
	err = 0;
	while (!exiting) {
		int ret = perf_buffer__poll(pb, 100);

		if (ret < 0 && ret != -EINTR) {
			fprintf(stderr, "failed to poll the perf buffer: %d\n",
				ret);
			err = 1;
			break;
		}
		if (time(NULL) != last) {
			last = time(NULL);
			print_counts(bpf_map__fd(skel->maps.counts));
		}
	}
cleanup:
	perf_buffer__free(pb);
	mixed_bpf__destroy(skel);
	return err;
}
