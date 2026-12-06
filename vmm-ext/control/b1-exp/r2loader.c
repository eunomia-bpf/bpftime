// R2 loader: ONE long-running bpftime syscall-server process that swaps whole
// programs (each with its fault rule compiled in) on request.
//
//   bpftime load ./r2loader <qemu> <6 offsets> <fifo> <initial.bpf.o>
//   echo "load /path/other.bpf.o" > fifo     -> close old link/prog, load+attach new
//
// Why one process instead of "kill loader, start new loader": bpftime removes
// its shared memory when the last syscall-server exits and no agent is alive
// (after `bpftime detach`, the QEMU agent is not counted as alive). The agent
// inside QEMU keeps the OLD segment mapped, so a fresh loader's programs are
// never seen on re-attach. Keeping this process alive keeps the segment.
//
// The controller does:  bpftime detach  ->  "load X" here  ->  bpftime attach.
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <syscall.h>
#include <time.h>
#include <unistd.h>
#include <linux/perf_event.h>
#include <linux/types.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "b1.h"

long elf_find_func_offset_from_file(const char *binary_path, const char *name);
#define BPF_TYPE_UPROBE_OVERRIDE 1008

static volatile sig_atomic_t exiting;
static void on_sig(int s) { exiting = 1; }
static unsigned long long now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static const char *qemu;
static struct b1_cfg cfg;
static struct bpf_object *obj;
static int pfd = -1, link_id = -1;

static void unload(void)
{
	if (link_id >= 0)
		close(link_id);
	if (pfd >= 0)
		close(pfd);
	if (obj)
		bpf_object__close(obj);
	obj = NULL;
	pfd = link_id = -1;
}

static int load(const char *path)
{
	unload();
	obj = bpf_object__open_file(path, NULL);
	if (!obj || bpf_object__load(obj)) {
		fprintf(stderr, "[r2] load %s failed\n", path);
		return -1;
	}
	__u32 zero = 0;
	bpf_map_update_elem(bpf_map__fd(bpf_object__find_map_by_name(obj, "cfg")),
			    &zero, &cfg, BPF_ANY);
	int prog = bpf_program__fd(bpf_object__find_program_by_name(obj, "b1_rw_complete"));
	long off = elf_find_func_offset_from_file(qemu, "virtio_blk_rw_complete");
	struct perf_event_attr a = { .size = sizeof(a), .type = BPF_TYPE_UPROBE_OVERRIDE,
				     .config1 = (__u64)(unsigned long)qemu, .config2 = off };
	pfd = syscall(__NR_perf_event_open, &a, -1, 0, -1, PERF_FLAG_FD_CLOEXEC);
	if (pfd < 0 || (link_id = bpf_prog_attach(prog, pfd, BPF_MODIFY_RETURN, 0)) < 0) {
		fprintf(stderr, "[r2] attach failed pfd=%d link=%d\n", pfd, link_id);
		return -1;
	}
	return 0;
}

int main(int argc, char **argv)
{
	if (argc < 10) {
		fprintf(stderr, "usage: %s <qemu> <6 offsets> <fifo> <initial.bpf.o>\n", argv[0]);
		return 1;
	}
	qemu = argv[1];
	cfg = (struct b1_cfg){ .valid = 1, .off_req_dev = atoi(argv[2]),
			       .off_req_sector = atoi(argv[3]), .off_req_type = atoi(argv[4]),
			       .off_dev_id = atoi(argv[5]), .off_dev_parent_bus = atoi(argv[6]),
			       .off_bus_parent = atoi(argv[7]) };
	const char *fifo = argv[8];
	struct sigaction sa = { .sa_handler = on_sig };
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);

	if (load(argv[9]))
		return 1;
	unlink(fifo);
	if (mkfifo(fifo, 0600)) {
		perror("mkfifo");
		return 1;
	}
	printf("[r2] t=%llu loaded %s\n", now_ns(), argv[9]);
	fflush(stdout);
	FILE *f = fdopen(open(fifo, O_RDWR), "r");
	char line[512];
	while (!exiting && fgets(line, sizeof(line), f)) {
		char *cmd = strtok(line, " \t\n"), *arg = strtok(NULL, " \t\n");
		if (cmd && !strcmp(cmd, "load") && arg) {
			unsigned long long t = now_ns();
			int r = load(arg);
			printf("[r2] t=%llu %s %s (%.3f ms)\n", t, r ? "FAILED" : "loaded",
			       arg, (now_ns() - t) / 1e6);
		} else if (cmd && !strcmp(cmd, "stats") && obj) {
			struct b1_stat s = {};
			__u32 k = B1_MAX_RULES;
			bpf_map_lookup_elem(bpf_map__fd(bpf_object__find_map_by_name(obj, "stats")),
					    &k, &s);
			printf("[r2] stats global: seen=%llu injected=%llu\n",
			       (unsigned long long)s.seen, (unsigned long long)s.injected);
		}
		fflush(stdout);
	}
	unload();
	unlink(fifo);
	return 0;
}
