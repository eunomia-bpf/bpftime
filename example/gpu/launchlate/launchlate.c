// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Copyright (c) 2020 Facebook */
#include <fcntl.h>
#include <gelf.h>
#include "./.output/launchlate.skel.h"
#include "../gpu_launchlate_common.h"

#define DEFAULT_UPROBE_SYMBOL_HINT "_Z9vectorAddPKfS0_Pf"

static Elf *open_elf(const char *path, int *fd_close)
{
	int fd;
	Elf *e;

	if (elf_version(EV_CURRENT) == EV_NONE) {
		warn("elf init failed\n");
		return NULL;
	}

	fd = open(path, O_RDONLY);
	if (fd < 0) {
		warn("Could not open %s: %s\n", path, strerror(errno));
		return NULL;
	}

	e = elf_begin(fd, ELF_C_READ, NULL);
	if (!e) {
		warn("elf_begin failed for %s: %s\n", path, elf_errmsg(-1));
		close(fd);
		return NULL;
	}

	if (elf_kind(e) != ELF_K_ELF) {
		warn("%s is not an ELF file\n", path);
		elf_end(e);
		close(fd);
		return NULL;
	}

	*fd_close = fd;
	return e;
}

static void close_elf(Elf *e, int fd_close)
{
	if (e)
		elf_end(e);
	if (fd_close >= 0)
		close(fd_close);
}

static char *find_defined_symbol_matching(const char *path, const char *needle)
{
	Elf *e = NULL;
	Elf_Scn *scn = NULL;
	Elf_Data *data = NULL;
	GElf_Shdr shdr;
	GElf_Sym sym;
	int fd = -1;

	e = open_elf(path, &fd);
	if (!e)
		return NULL;

	while ((scn = elf_nextscn(e, scn))) {
		if (!gelf_getshdr(scn, &shdr))
			continue;
		if (!(shdr.sh_type == SHT_SYMTAB || shdr.sh_type == SHT_DYNSYM))
			continue;

		data = NULL;
		while ((data = elf_getdata(scn, data))) {
			int i;

			for (i = 0; gelf_getsym(data, i, &sym); i++) {
				const char *name;

				if (sym.st_shndx == SHN_UNDEF)
					continue;
				if (GELF_ST_TYPE(sym.st_info) != STT_FUNC)
					continue;

				name = elf_strptr(e, shdr.sh_link, sym.st_name);
				if (!name || strcmp(name, needle) != 0)
					continue;

				name = strdup(name);
				close_elf(e, fd);
				return (char *)name;
			}
		}
	}

	close_elf(e, fd);
	return NULL;
}

int main(int argc, char **argv)
{
	struct launchlate_bpf *skel;
	int err;
	const char *binary_path = "./vec_add";
	const char *symbol_hint = DEFAULT_UPROBE_SYMBOL_HINT;
	char *func_name = NULL;

	if (argc > 1)
		binary_path = argv[1];
	if (argc > 2)
		symbol_hint = argv[2];

	func_name = find_defined_symbol_matching(binary_path, symbol_hint);
	if (!func_name) {
		fprintf(stderr,
			"Failed to find a defined symbol exactly matching '%s' in %s\n",
			symbol_hint, binary_path);
		return 1;
	}

	bpftime_example_setup(true, true);
	BPFTIME_EXAMPLE_OPEN_LOAD(launchlate_bpf, skel, err, cleanup);

	err = bpftime_launchlate_calibrate_clock(bpf_map__fd(skel->maps.clock_offset));
	if (err)
		goto cleanup;

	printf("Attaching uprobe: binary_path='%s', func_name='%s' (auto-resolved from ELF)\n",
	       binary_path, func_name);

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
		goto cleanup;
	}

	/* Attach kprobe */
	err = launchlate_bpf__attach(skel);
	if (err) {
		fprintf(stderr, "Failed to attach BPF kprobe\n");
		goto cleanup;
	}

	printf("\nMonitoring CUDA kernel launch latency (uprobe: %s:%s)... Hit Ctrl-C to end.\n",
	       binary_path, func_name);
	/* stdout is fully buffered when redirected to a file; flush the banner
	 * immediately and keep printing the histogram in the loop (each
	 * print_histogram fflushes) so a 'timeout -s SIGKILL' still leaves the
	 * "Monitoring ..." output and periodic samples for the CI grep. */
	fflush(stdout);

	while (!bpftime_example_exiting) {
		sleep(1);
		bpftime_launchlate_print_histogram(
			bpf_map__fd(skel->maps.time_histogram),
			bpf_map__fd(skel->maps.queue_state));
	}

cleanup:
	free(func_name);
	launchlate_bpf__destroy(skel);
	return err < 0 ? -err : 0;
}
