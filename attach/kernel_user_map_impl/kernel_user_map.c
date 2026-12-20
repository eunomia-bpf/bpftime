/* SPDX-License-Identifier: MIT
 * Copyright (c) 2022, eunomia-bpf org
 */
#define _GNU_SOURCE
#include "kernel_user_map.h"
#include "bpftime_shm.h"
#include <bpftime_runtime_rs.h>
#include <bpf/bpf.h>
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <string.h>
#include <sys/mman.h>

enum {
	ARRAY = KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_ARRAY,
	PERCPU = KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_PERCPU_ARRAY,
	PERF = KERNEL_USER_MAP_OFFSET + BPF_MAP_TYPE_PERF_EVENT_ARRAY,
};

struct managed_shared_memory;
void *bpftime_kernel_user_alloc_bytes(struct managed_shared_memory *, size_t);
void bpftime_kernel_user_free_bytes(struct managed_shared_memory *, void *);

struct local_map {
	struct kernel_map_slot slot;
	uint8_t *mapping;
	size_t length;
	uint32_t value_size, max_entries;
	bool readonly;
};

static struct local_map maps[DEFAULT_MAX_FD_COUNT];

static size_t stride(uint32_t size)
{
	return ((size_t)size + 7) & ~(size_t)7;
}

static bool map_info(int fd, struct bpf_map_info *info)
{
	uint32_t len = sizeof(*info);
	return bpf_obj_get_info_by_fd(fd, info, &len) == 0;
}

void *bpftime_kernel_user_map_alloc(int id, const char *name,
				    bpftime_map_attr attr,
				    struct managed_shared_memory *memory,
				    int *err_out)
{
	(void)name;
	int type = attr.type, kernel_id = (int)attr.kernel_bpf_map_id;
	uint32_t size = attr.value_size, count = attr.max_ents;
	bool local = type == ARRAY && kernel_id <= 0;
	if (type == PERF) {
		long online = sysconf(_SC_NPROCESSORS_ONLN);
		count = online > 0 ? online : 0;
		size = 0;
	} else if (kernel_id > 0 && (type != ARRAY || !size || !count)) {
		int fd = bpf_map_get_fd_by_id(kernel_id);
		if (fd >= 0) {
			struct bpf_map_info info = { 0 };
			if (map_info(fd, &info)) {
				size = info.value_size;
				if (type == ARRAY)
					count = info.max_entries;
			}
			close(fd);
		}
	}

	size_t width = size, n = local ? count : 1;
	if (type == PERCPU) {
		int cpus = libbpf_num_possible_cpus();
		if (cpus <= 0)
			cpus = bpftime_possible_cpus();
		if (cpus <= 0)
			goto fail;
		width = stride(size);
		n = cpus;
	}
	struct kernel_user_map *map;
	if (n && width > (SIZE_MAX - sizeof(*map)) / n)
		goto fail;
	map = bpftime_kernel_user_alloc_bytes(memory, sizeof(*map) + width * n);
	if (!map)
		goto fail;
	*map = (struct kernel_user_map){ .slot = id,
					 .value_size = size,
					 .max_entries = count,
					 .kernel_id = kernel_id,
					 .ring_id = -1,
					 .dummy = UINT32_MAX };
	memset(map + 1, 0, width * n);
	if (type == PERF)
		bpftime_init_perf_array(map);
	return map;
fail:
	if (err_out)
		*err_out = -ENOMEM;
	return NULL;
}

void bpftime_kernel_user_map_free(int type, void *impl,
				  struct managed_shared_memory *memory)
{
	struct kernel_user_map *map = impl;
	if (!map)
		return;
	if (type == PERF)
		bpftime_free_perf_array(map);
	else if (map->slot < DEFAULT_MAX_FD_COUNT) {
		struct local_map *local = &maps[map->slot];
		if (take_slot(&local->slot)) {
			if (local->mapping)
				munmap(local->mapping, local->length);
			local->mapping = NULL;
			close_slot(&local->slot);
		}
	}
	bpftime_kernel_user_free_bytes(memory, map);
}

static void map_array(struct local_map *local, int fd)
{
	struct bpf_map_info info = { 0 };
	if (!map_info(fd, &info))
		return;
	local->value_size = info.value_size;
	local->max_entries = info.max_entries;
	if (!(info.map_flags & BPF_F_MMAPABLE))
		return;
	size_t length = stride(info.value_size) * info.max_entries;
	local->readonly = (info.map_flags & BPF_F_RDONLY_PROG) != 0;
	int prot = local->readonly ? PROT_READ : PROT_READ | PROT_WRITE;
	void *p = mmap(NULL, length, prot, MAP_SHARED, fd, 0);
	if (p != MAP_FAILED) {
		local->mapping = p;
		local->length = length;
	}
}

static int kernel_fd(int type, const struct kernel_user_map *map)
{
	if (map->slot >= DEFAULT_MAX_FD_COUNT)
		return -ENOSPC;
	struct local_map *local = &maps[map->slot];
	int rc = claim_slot(&local->slot, map->kernel_id);
	if (rc < 0)
		return rc;
	if (rc) {
		int fd = bpf_map_get_fd_by_id(map->kernel_id);
		if (fd < 0)
			return publish_slot(&local->slot, fd);
		local->value_size = map->value_size;
		if (type == ARRAY)
			map_array(local, fd);
		publish_slot(&local->slot, fd);
	}
	return local->slot.fd;
}

// An array can be backed by this segment or by a kernel mapping. Otherwise
// return the kernel fd for the syscall path. Only negative results are errors.
static int resolve(int type, struct kernel_user_map *map, const void *key,
		   void **element, uint32_t *size, bool write)
{
	if (type == PERF) {
		if (*(const uint32_t *)key >= map->max_entries)
			return -EINVAL;
		*element = &map->dummy;
		*size = 0;
		return 0;
	}
	if (type == ARRAY && map->kernel_id <= 0) {
		uint32_t k = *(const uint32_t *)key;
		if (k >= map->max_entries)
			return -ENOENT;
		*size = map->value_size;
		*element = (uint8_t *)(map + 1) + (size_t)k * *size;
		return 0;
	}
	int fd = kernel_fd(type, map);
	if (fd < 0)
		return fd;
	const struct local_map *local = &maps[map->slot];
	*size = local->value_size;
	if (local->mapping && !(write && local->readonly)) {
		uint32_t k = *(const uint32_t *)key;
		if (k >= local->max_entries)
			return -ENOENT;
		// Kernel mmapable arrays pad every element to eight bytes.
		*element = local->mapping + (size_t)k * stride(*size);
	}
	return fd;
}

void *bpftime_kernel_user_map_lookup(int type, void *impl, const void *key)
{
	struct kernel_user_map *map = impl;
	void *element = NULL;
	uint32_t size;
	int fd = resolve(type, map, key, &element, &size, false);
	if (fd < 0 || element)
		return element;
	if (!size || size > map->value_size ||
	    bpf_map_lookup_elem(fd, key, map + 1) < 0)
		return NULL;
	return map + 1;
}

long bpftime_kernel_user_map_update(int type, void *impl, const void *key,
				    const void *value, uint64_t flags)
{
	void *element = NULL;
	uint32_t size;
	int fd = resolve(type, impl, key, &element, &size, true);
	if (fd < 0)
		return fd;
	if (!element)
		return bpf_map_update_elem(fd, key, value, flags);
	if (size)
		memcpy(element, value, size);
	return 0;
}

long bpftime_kernel_user_map_delete(int type, void *impl, const void *key)
{
	void *element = NULL;
	uint32_t size;
	int fd = resolve(type, impl, key, &element, &size, true);
	if (fd < 0)
		return fd;
	if (!element)
		return bpf_map_delete_elem(fd, key);
	memset(element, 0, size);
	return 0;
}

int bpftime_kernel_user_map_next_key(int type, void *impl, const void *key,
				     void *next_key)
{
	struct kernel_user_map *map = impl;
	if (type != ARRAY && type != PERF) {
		int fd = kernel_fd(type, map);
		return fd < 0 ? fd : bpf_map_get_next_key(fd, key, next_key);
	}
	uint32_t k = key ? *(const uint32_t *)key : 0;
	if (!key || k >= map->max_entries) {
		if (key && type == PERF)
			return -EINVAL;
		*(uint32_t *)next_key = 0;
		return 0;
	}
	if (k + 1 == map->max_entries)
		return -ENOENT;
	*(uint32_t *)next_key = k + 1;
	return 0;
}

long bpftime_kernel_prog_test_run(int prog_fd, const void *ctx_in,
				  unsigned long ctx_size, unsigned long *retval)
{
	LIBBPF_OPTS(bpf_test_run_opts, run_opts, .ctx_in = (void *)ctx_in,
		    .ctx_size_in = (__u32)ctx_size);
	if (bpf_prog_test_run_opts(prog_fd, &run_opts) < 0)
		return -errno;
	*retval = run_opts.retval;
	return 0;
}

// Byte offset of member `name` in struct/union `type_id`, looking through
// anonymous members. On success *member_type is the member's resolved type.
// Read the BTF UAPI fields directly instead of libbpf's static inline
// accessors in bpf/btf.h: those calls make GCC record the ExternalProject
// build-tree header (build/libbpf/bpf/btf.h) in this TU's gcno, while the
// integrated-test jobs only receive the gcno/gcda artifacts; lcov 2.x then
// aborts coverage capture because the header is absent there.
static long btf_member_offset(const struct btf *btf, int type_id,
			      const char *name, int *member_type)
{
	const struct btf_type *type = btf__type_by_id(btf, type_id);
	if (type == NULL || (BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT &&
			     BTF_INFO_KIND(type->info) != BTF_KIND_UNION))
		return -1;
	const struct btf_member *member = (const struct btf_member *)(type + 1);
	const uint32_t member_count = BTF_INFO_VLEN(type->info);
	for (uint32_t i = 0; i < member_count; i++, member++) {
		const uint32_t bit_offset =
			BTF_INFO_KFLAG(type->info) ?
				BTF_MEMBER_BIT_OFFSET(member->offset) :
				member->offset;
		const long offset = (long)(bit_offset / 8);
		const int resolved = btf__resolve_type(btf, member->type);
		const char *member_name =
			btf__name_by_offset(btf, member->name_off);
		if (member_name != NULL && member_name[0] != '\0') {
			if (strcmp(member_name, name) != 0)
				continue;
			*member_type = resolved;
			return offset;
		}
		const long inner =
			btf_member_offset(btf, resolved, name, member_type);
		if (inner >= 0)
			return offset + inner;
	}
	return -1;
}

bool bpftime_resolve_kernel_task_layout(unsigned long *task_size,
					long *tpbase_offset, long *pid_offset,
					long *tgid_offset)
{
	struct btf *btf = btf__parse_raw("/sys/kernel/btf/vmlinux");
	if (btf == NULL || libbpf_get_error(btf) != 0)
		return false;

#if defined(__x86_64__)
	const char *path[] = { "thread", "fsbase" };
#else
	const char *path[] = { "thread", "uw", "tp_value" };
#endif
	bool found = false;
	for (__u32 id = 1; id < btf__type_cnt(btf); id++) {
		const struct btf_type *type = btf__type_by_id(btf, id);
		if (type == NULL ||
		    BTF_INFO_KIND(type->info) != BTF_KIND_STRUCT ||
		    BTF_INFO_VLEN(type->info) == 0)
			continue;
		const char *name = btf__name_by_offset(btf, type->name_off);
		if (name == NULL || strcmp(name, "task_struct") != 0)
			continue;
		found = true;
		int64_t size = btf__resolve_size(btf, (int)id);
		if (size >= (int64_t)sizeof(void *))
			*task_size = (unsigned long)size;
		*pid_offset = *tgid_offset = -1;
		const char *names[] = { "pid", "tgid" };
		long *fields[] = { pid_offset, tgid_offset };
		for (size_t i = 0; i < 2; ++i) {
			int member_type = 0;
			long offset = btf_member_offset(btf, id, names[i],
							&member_type);
			if (offset >= 0 &&
			    (size_t)offset + sizeof(uint32_t) <= *task_size &&
			    btf__resolve_size(btf, member_type) ==
				    sizeof(uint32_t))
				*fields[i] = offset;
		}
		long offset = 0;
		int type_id = (int)id;
		for (size_t i = 0; i < sizeof(path) / sizeof(*path); ++i) {
			long m = btf_member_offset(btf, type_id, path[i],
						   &type_id);
			if (m < 0) {
				offset = -1;
				break;
			}
			offset += m;
		}
		if ((*tpbase_offset = offset) >= 0)
			break;
	}
	btf__free(btf);
	return found;
}
