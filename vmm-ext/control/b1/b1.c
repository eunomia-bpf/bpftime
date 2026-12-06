// B1 loader + rule server.
//
// Usage (under bpftime's syscall-server, i.e. `bpftime load`):
//   bpftime load ./b1 <qemu-binary> <off_req_dev> <off_req_sector> <off_req_type> <off_dev_id> [fifo]
// The program is attached ONCE as a uprobe_override on virtio_blk_rw_complete.
// After that, rules are changed only by writing lines into the FIFO
// (the scripts always pass $VMDIR/rulectl.fifo, see ../env.sh), which is what rulectl.sh does:
//   set <idx> dev=vdc [op=read|write|any] [start=S] [end=E] [permille=P] [err=5]
//   off <idx>|all
//   stats
// Every applied command is logged with a CLOCK_MONOTONIC timestamp (ns), the
// same clock the eBPF side uses for first_inject_ns.
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <linux/types.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "b1.h"
#include "b1.skel.h"
#include "attach_override.h"

static volatile sig_atomic_t exiting;
static void on_sig(int s) { exiting = 1; }

static unsigned long long now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec * 1000000000ULL + ts.tv_nsec;
}

static int rules_fd, stats_fd, debug_fd;

static void print_stats(void)
{
	__u32 dk = 0;
	struct b1_debug d = {};
	bpf_map_lookup_elem(debug_fd, &dk, &d);
	printf("[b1] last event: step=%u req=%#llx dev=%#llx proxy=%#llx name=\"%s\" sector=%llu type=%u\n",
	       d.step, (unsigned long long)d.req, (unsigned long long)d.dev,
	       (unsigned long long)d.proxy, d.name,
	       (unsigned long long)d.sector, d.type);
	for (__u32 i = 0; i <= B1_MAX_RULES; i++) {
		struct b1_stat s = {};
		struct b1_rule r = {};
		bpf_map_lookup_elem(stats_fd, &i, &s);
		if (i == B1_MAX_RULES) {
			printf("[b1] stats global: seen=%llu injected=%llu\n",
			       (unsigned long long)s.seen,
			       (unsigned long long)s.injected);
			continue;
		}
		bpf_map_lookup_elem(rules_fd, &i, &r);
		if (!r.enabled && !s.seen)
			continue;
		printf("[b1] stats rule %u (%s dev=%s): seen=%llu injected=%llu first_inject_ns=%llu\n",
		       i, r.enabled ? "on" : "off", r.dev,
		       (unsigned long long)s.seen,
		       (unsigned long long)s.injected,
		       (unsigned long long)s.first_inject_ns);
	}
}

static void handle(char *line)
{
	unsigned long long t = now_ns();
	char *cmd = strtok(line, " \t\n");
	if (!cmd)
		return;
	if (!strcmp(cmd, "stats")) {
		print_stats();
	} else if (!strcmp(cmd, "off")) {
		char *a = strtok(NULL, " \t\n");
		struct b1_rule r = {};
		for (__u32 i = 0; i < B1_MAX_RULES; i++) {
			if (a && strcmp(a, "all") && (__u32)atoi(a) != i)
				continue;
			bpf_map_update_elem(rules_fd, &i, &r, BPF_ANY);
		}
		printf("[b1] t=%llu applied: off %s\n", t, a ? a : "all");
	} else if (!strcmp(cmd, "set")) {
		char *a = strtok(NULL, " \t\n");
		if (!a || atoi(a) < 0 || atoi(a) >= B1_MAX_RULES) {
			printf("[b1] bad index\n");
			return;
		}
		__u32 idx = atoi(a);
		struct b1_rule r = { .enabled = 1, .op = B1_OP_ANY,
				     .permille = 1000, .err = EIO,
				     .sector_lo = 0, .sector_hi = ULLONG_MAX };
		strcpy(r.dev, "vdc");
		for (char *kv; (kv = strtok(NULL, " \t\n"));) {
			char *v = strchr(kv, '=');
			if (!v)
				continue;
			*v++ = 0;
			if (!strcmp(kv, "dev"))
				snprintf(r.dev, sizeof(r.dev), "%s", v);
			else if (!strcmp(kv, "op"))
				r.op = !strcmp(v, "read")  ? B1_OP_READ :
				       !strcmp(v, "write") ? B1_OP_WRITE :
							     B1_OP_ANY;
			else if (!strcmp(kv, "start"))
				r.sector_lo = strtoull(v, NULL, 0);
			else if (!strcmp(kv, "end"))
				r.sector_hi = strtoull(v, NULL, 0);
			else if (!strcmp(kv, "permille"))
				r.permille = atoi(v);
			else if (!strcmp(kv, "err"))
				r.err = atoi(v);
		}
		struct b1_stat zero = {};
		bpf_map_update_elem(stats_fd, &idx, &zero, BPF_ANY);
		bpf_map_update_elem(rules_fd, &idx, &r, BPF_ANY);
		printf("[b1] t=%llu applied: set %u dev=%s op=%u sectors=[%llu,%llu] permille=%u err=%d\n",
		       t, idx, r.dev, r.op, (unsigned long long)r.sector_lo,
		       (unsigned long long)r.sector_hi, r.permille, r.err);
	} else {
		printf("[b1] unknown command: %s\n", cmd);
	}
	fflush(stdout);
}

int main(int argc, char **argv)
{
	if (argc < 8) {
		fprintf(stderr,
			"usage: %s <qemu> <off_req_dev> <off_req_sector> <off_req_type> <off_dev_id> <off_dev_parent_bus> <off_bus_parent> [fifo]\n",
			argv[0]);
		return 1;
	}
	const char *qemu = argv[1];
	char fifo_default[PATH_MAX];
	snprintf(fifo_default, sizeof(fifo_default), "%s/vm/rulectl.fifo",
		 getenv("HOME") ? getenv("HOME") : "/tmp");
	const char *fifo = argc > 8 ? argv[8] : fifo_default;

	struct sigaction sa = { .sa_handler = on_sig }; // no SA_RESTART
	sigaction(SIGINT, &sa, NULL);
	sigaction(SIGTERM, &sa, NULL);

	struct b1_bpf *skel = b1_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "open/load failed\n");
		return 1;
	}
	rules_fd = bpf_map__fd(skel->maps.rules);
	stats_fd = bpf_map__fd(skel->maps.stats);

	struct b1_cfg c = { .valid = 1,
			    .off_req_dev = atoi(argv[2]),
			    .off_req_sector = atoi(argv[3]),
			    .off_req_type = atoi(argv[4]),
			    .off_dev_id = atoi(argv[5]),
			    .off_dev_parent_bus = atoi(argv[6]),
			    .off_bus_parent = atoi(argv[7]) };
	debug_fd = bpf_map__fd(skel->maps.debug);
	__u32 zero = 0;
	bpf_map_update_elem(bpf_map__fd(skel->maps.cfg), &zero, &c, BPF_ANY);

	int err = bpf_prog_attach_uprobe_with_override(
		bpf_program__fd(skel->progs.b1_rw_complete), qemu,
		"virtio_blk_rw_complete");
	if (err) {
		fprintf(stderr, "attach failed: %d\n", err);
		goto out;
	}
	unlink(fifo);
	if (mkfifo(fifo, 0600)) {
		perror("mkfifo");
		err = 1;
		goto out;
	}
	printf("[b1] attached to %s:virtio_blk_rw_complete; offsets dev=%u sector=%u type=%u id=%u; rules via %s\n",
	       qemu, c.off_req_dev, c.off_req_sector, c.off_req_type,
	       c.off_dev_id, fifo);
	fflush(stdout);

	int fd = open(fifo, O_RDWR); // RDWR: never sees EOF
	FILE *f = fdopen(fd, "r");
	char line[512];
	while (!exiting && fgets(line, sizeof(line), f))
		handle(line);
	print_stats();
	fclose(f);
	unlink(fifo);
out:
	b1_bpf__destroy(skel);
	return err;
}
