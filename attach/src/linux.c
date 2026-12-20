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

struct batch {
	size_t index, skip, count, left;
	char *path;
	uintptr_t *addr;
	bool symbols;
};

// Snapshot names with their load biases or bases. No file I/O under the lock.
static int capture(struct dl_phdr_info *m, size_t size, void *data)
{
	struct batch *b = data;
	size_t idx = b->index++;
	if (b->skip) {
		b->skip--;
		return 0;
	}
	const char *name = m->dlpi_name && *m->dlpi_name ? m->dlpi_name : (idx == 0 ? b->path : "");
	size_t len = strnlen(name, b->left);
	if (len == b->left || b->count == 128)
		return 1;
	if (name != b->path)
		memcpy(b->path, name, len + 1);
	b->path += len + 1;
	b->left -= len + 1;
	uintptr_t base = UINTPTR_MAX;
	for (int i = 0; !b->symbols && i < m->dlpi_phnum; i++) {
		const ElfW(Phdr) *p = &m->dlpi_phdr[i];
		uintptr_t start = m->dlpi_addr + p->p_vaddr - p->p_offset;
		if (p->p_type == PT_LOAD && start < base)
			base = start;
	}
	b->addr[b->count++] = base == UINTPTR_MAX ? m->dlpi_addr : base;
	return 0;
}

size_t bpftime_modules(size_t skip, char *path, uintptr_t *addr, bool symbols)
{
	struct batch b = { 0, skip, 0, PATH_MAX, path, addr, symbols };
	dl_iterate_phdr(capture, &b);
	return b.count;
}

const void *bpftime_map_elf(const char *path, size_t *size)
{
	if (!path || !*path)
		return NULL;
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
	if (!name || !buf)
		return NULL;
	unsigned pid;
	unsigned long long lo, hi;
	int n;
	if (sscanf(name, "/proc/%u/map_files/%llx-%llx%n", &pid, &lo, &hi, &n) != 3 ||
	    name[n])
		return name;
	return (pid_t)pid == getpid() && bpftime_mapped_path(lo, hi, buf) ? buf : NULL;
}
