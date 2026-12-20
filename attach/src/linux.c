// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include "uprobe.h"
#include <fcntl.h>
#include <limits.h>
#include <link.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#pragma GCC visibility push(hidden)

bool bpftime_file_id(const char *path, uint64_t *id)
{
	struct stat st;
	if (stat(path, &st))
		return false;
	id[0] = st.st_ino;
	id[1] = major(st.st_dev);
	id[2] = minor(st.st_dev);
	return true;
}

struct module {
	size_t skip;
	uintptr_t bias, base;
	char *path;
};

// Copy one loader entry. Never stat or scan files under the loader lock.
static int capture(struct dl_phdr_info *m, size_t size, void *data)
{
	struct module *out = data;
	if (out->skip--)
		return 0;
	const char *name = m->dlpi_name ? m->dlpi_name : "";
	size_t len = strnlen(name, PATH_MAX);
	if (len == PATH_MAX)
		return -1;
	memcpy(out->path, name, len + 1);
	out->bias = m->dlpi_addr;
	uintptr_t base = UINTPTR_MAX;
	for (int i = 0; i < m->dlpi_phnum; i++) {
		const ElfW(Phdr) *p = &m->dlpi_phdr[i];
		if (p->p_type == PT_LOAD) {
			uintptr_t start = out->bias + p->p_vaddr - p->p_offset;
			if (start < base)
				base = start;
		}
	}
	out->base = base == UINTPTR_MAX ? out->bias : base;
	return 1;
}

int bpftime_module(size_t index, char *path, uintptr_t *base, uintptr_t *bias)
{
	struct module m = { .skip = index, .path = path };
	int rc = dl_iterate_phdr(capture, &m);
	*base = m.base;
	*bias = m.bias;
	return rc;
}

const void *bpftime_map_elf(const char *path, size_t *size)
{
	int fd = open(path, O_RDONLY | O_CLOEXEC);
	if (fd < 0)
		return NULL;
	struct stat st;
	void *p = MAP_FAILED;
	if (!fstat(fd, &st) && st.st_size >= 64 && st.st_size <= PTRDIFF_MAX) {
		*size = st.st_size;
		p = mmap(NULL, *size, PROT_READ, MAP_PRIVATE, fd, 0);
	}
	close(fd);
	return p == MAP_FAILED ? NULL : p;
}

void *find_module_export_by_name(const char *module, const char *symbol)
{
	if (!symbol)
		return NULL;
	if (!module || !*module)
		return dlsym(RTLD_DEFAULT, symbol);
	void *handle = dlopen(module, RTLD_LAZY | RTLD_NOLOAD);
	if (!handle)
		return NULL;
	void *p = dlsym(handle, symbol);
	dlclose(handle);
	return p;
}

extern bool bpftime_mapped_path(uint64_t, uint64_t, char *);

const char *bpftime_uprobe_path(const char *name, char *buf)
{
	unsigned pid;
	unsigned long long lo, hi;
	int n;
	if (sscanf(name, "/proc/%u/map_files/%llx-%llx%n", &pid, &lo, &hi, &n) != 3 ||
	    name[n])
		return name;
	return (pid_t)pid == getpid() && bpftime_mapped_path(lo, hi, buf) ? buf : NULL;
}
