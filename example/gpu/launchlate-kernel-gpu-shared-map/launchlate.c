// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include "./.output/launchlate.skel.h"
#include "../gpu_launchlate_common.h"

int main(int argc, char **argv)
{
	struct launchlate_bpf *skel;
	int err;
	const char *uprobe_spec = "./vec_add:_Z16cudaLaunchKernelIcE9cudaErrorPT_4dim3S3_PPvmP11CUstream_st";
	char *binary_path = NULL;
	char *func_name = NULL;
	char *colon_pos = NULL;

	/* Parse command line arguments */
	if (argc > 1)
		uprobe_spec = argv[1];

	/* Parse binary_path:func_name format */
	binary_path = strdup(uprobe_spec);
	if (!binary_path) {
		fprintf(stderr, "Failed to allocate memory\n");
		return 1;
	}

	colon_pos = strchr(binary_path, ':');
	if (colon_pos) {
		*colon_pos = '\0';
		func_name = colon_pos + 1;
	} else {
		fprintf(stderr, "Invalid uprobe format. Expected: binary_path:func_name\n");
		free(binary_path);
		return 1;
	}

	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(launchlate_bpf, skel, err, cleanup);

	err = bpftime_launchlate_calibrate_clock(bpf_map__fd(skel->maps.clock_offset));
	if (err) {
		free(binary_path);
		goto cleanup;
	}

	printf("Attaching uprobe: binary_path='%s', func_name='%s'\n", binary_path, func_name);

	/* Manually attach uprobe with configurable name */
	LIBBPF_OPTS(bpf_uprobe_opts, uprobe_opts,
		.func_name = func_name,
		.retprobe = false,
	);

	skel->links.uprobe_cuda_launch = bpf_program__attach_uprobe_opts(
		skel->progs.uprobe_cuda_launch, -1, binary_path, 0, &uprobe_opts);
	if (!skel->links.uprobe_cuda_launch) {
		err = -errno;
		fprintf(stderr, "Failed to attach uprobe to '%s:%s': %s\n",
			binary_path, func_name, strerror(errno));
		free(binary_path);
		goto cleanup;
	}

	/* Attach kprobe */
	err = launchlate_bpf__attach(skel);
	if (err) {
		fprintf(stderr, "Failed to attach BPF kprobe\n");
		free(binary_path);
		goto cleanup;
	}

	printf("\nMonitoring CUDA kernel launch latency (uprobe: %s:%s)... Hit Ctrl-C to end.\n",
	       binary_path, func_name);

	while (!bpftime_example_exiting) {
		sleep(2);  // Update every 2 seconds
		bpftime_launchlate_print_histogram(
			bpf_map__fd(skel->maps.time_histogram), -1);
	}

	free(binary_path);
cleanup:
	launchlate_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
