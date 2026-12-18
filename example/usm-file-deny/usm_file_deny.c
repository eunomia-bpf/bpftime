/* SPDX-License-Identifier: MIT
 *
 * Loader for usm_file_deny: fills the denied path list (the arguments, or
 * /etc/passwd by default) and prints how many opens were denied.
 */
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include <bpf/libbpf.h>
#include <bpf/bpf.h>
#include "usm_file_deny.h"
#include "usm_file_deny.skel.h"

static volatile bool exiting = false;

static void sig_handler(int sig)
{
	exiting = true;
}

int main(int argc, char **argv)
{
	static const char *default_paths[] = { "/etc/passwd" };
	const char **paths = argc > 1 ? (const char **)argv + 1 : default_paths;
	int path_count = argc > 1 ? argc - 1 : 1;
	struct usm_file_deny_bpf *skel;
	__u64 last = 0;
	int err;

	setvbuf(stdout, NULL, _IOLBF, 0);
	signal(SIGINT, sig_handler);
	signal(SIGTERM, sig_handler);

	skel = usm_file_deny_bpf__open_and_load();
	if (!skel) {
		fprintf(stderr, "Failed to open and load BPF skeleton\n");
		return 1;
	}
	for (int i = 0; i < path_count; i++) {
		struct path_key key = {};
		__u8 one = 1;

		if (strlen(paths[i]) >= sizeof(key.path)) {
			fprintf(stderr, "Path too long: %s\n", paths[i]);
			err = 1;
			goto cleanup;
		}
		strcpy(key.path, paths[i]);
		err = bpf_map_update_elem(bpf_map__fd(skel->maps.denied_paths),
					  &key, &one, BPF_ANY);
		if (err) {
			fprintf(stderr, "Failed to add %s: %d\n", paths[i], err);
			goto cleanup;
		}
		printf("deny open: %s\n", paths[i]);
	}
	err = usm_file_deny_bpf__attach(skel);
	if (err) {
		fprintf(stderr, "Failed to attach BPF skeleton\n");
		goto cleanup;
	}
	while (!exiting) {
		__u32 zero = 0;
		__u64 count = 0;

		sleep(1);
		bpf_map_lookup_elem(bpf_map__fd(skel->maps.denied_count), &zero,
				    &count);
		if (count != last) {
			printf("denied opens: %llu\n", (unsigned long long)count);
			last = count;
		}
	}
cleanup:
	usm_file_deny_bpf__destroy(skel);
	return err != 0;
}
