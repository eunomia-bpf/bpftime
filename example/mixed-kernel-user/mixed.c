// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Loads a kprobe on do_unlinkat and a uprobe on libc malloc that share one
 * hash map, then prints both counters per pid every second. */
#include <errno.h>
#include <inttypes.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include "mixed.skel.h"

static volatile bool exiting;

static void sig_handler(int sig)
{
	exiting = true;
}

/* Prints "pid=P kernel unlinks: N user mallocs: M" for every pid seen. */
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
		       " user mallocs: %" PRIu64 "\n",
		       pids[i], kernel, user);
	}
	fflush(stdout);
}

int main(int argc, char **argv)
{
	struct mixed_bpf *skel;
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
	printf("attached\n");
	fflush(stdout);
	while (!exiting) {
		sleep(1);
		print_counts(bpf_map__fd(skel->maps.counts));
	}
	err = 0;
cleanup:
	mixed_bpf__destroy(skel);
	return err;
}
