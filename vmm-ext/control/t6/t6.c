// T6 loader. Usage: ./t6 uprobe|override [path-to-victim]
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "t6.skel.h"
#include "attach_override.h"

static volatile bool exiting;
static void on_sig(int s) { exiting = true; }

int main(int argc, char **argv)
{
	const char *mode = argc > 1 ? argv[1] : "uprobe";
	const char *victim = argc > 2 ? argv[2] : "./victim";
	const char *func = "virtio_blk_rw_complete";
	signal(SIGINT, on_sig);
	signal(SIGTERM, on_sig);

	struct t6_bpf *skel = t6_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "open/load failed\n");
		return 1;
	}
	int err = 0;
	if (!strcmp(mode, "override")) {
		err = bpf_prog_attach_uprobe_with_override(
			bpf_program__fd(skel->progs.set_ret_override), victim,
			func);
	} else {
		long off = elf_find_func_offset_from_file(victim, func);
		if (off < 0) {
			fprintf(stderr, "symbol %s not found in %s\n", func,
				victim);
			err = 1;
			goto out;
		}
		struct bpf_link *l = bpf_program__attach_uprobe(
			skel->progs.set_ret_uprobe, false, -1, victim, off);
		err = l ? 0 : 1;
	}
	if (err) {
		fprintf(stderr, "attach (%s) failed: %d\n", mode, err);
		goto out;
	}
	printf("[t6] mode=%s attached to %s:%s; eBPF sets ret=-EIO\n", mode,
	       victim, func);
	fflush(stdout);
	while (!exiting) {
		sleep(1);
		__u32 k = 0;
		__u64 v = 0;
		bpf_map_lookup_elem(bpf_map__fd(skel->maps.hits), &k, &v);
		printf("[t6] eBPF hits=%llu\n", (unsigned long long)v);
		fflush(stdout);
	}
out:
	t6_bpf__destroy(skel);
	return err;
}
