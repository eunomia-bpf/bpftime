/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * Drives the intercepted bpf() syscall (LD_PRELOAD of bpftime-syscall-server)
 * to observe the errno and key handling of BPF_MAP_LOOKUP_ELEM and
 * BPF_MAP_LOOKUP_AND_DELETE_ELEM from a real caller. Each check prints one
 * "name=value" line; the Catch2 test parses them.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

static int bpf_call(int cmd, union bpf_attr *attr)
{
	return (int)syscall(__NR_bpf, cmd, attr, sizeof(*attr));
}

static int map_create(int type, unsigned int key_size,
		      unsigned int value_size, unsigned int max_entries,
		      unsigned int flags)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_type = type;
	attr.key_size = key_size;
	attr.value_size = value_size;
	attr.max_entries = max_entries;
	attr.map_flags = flags;
	return bpf_call(BPF_MAP_CREATE, &attr);
}

static int map_update(int fd, const void *key, const void *value,
		      unsigned long long flags)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.value = (unsigned long long)(unsigned long)value;
	attr.flags = flags;
	return bpf_call(BPF_MAP_UPDATE_ELEM, &attr);
}

static int map_lookup(int fd, const void *key, void *value)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.value = (unsigned long long)(unsigned long)value;
	return bpf_call(BPF_MAP_LOOKUP_ELEM, &attr);
}

static int map_lookup_and_delete(int fd, const void *key, void *value)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.value = (unsigned long long)(unsigned long)value;
	return bpf_call(BPF_MAP_LOOKUP_AND_DELETE_ELEM, &attr);
}

static int map_delete(int fd, const void *key)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	return bpf_call(BPF_MAP_DELETE_ELEM, &attr);
}

static int map_get_next_key(int fd, const void *key, void *next_key)
{
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.next_key = (unsigned long long)(unsigned long)next_key;
	return bpf_call(BPF_MAP_GET_NEXT_KEY, &attr);
}

/* bpf(cmd, NULL, size): the kernel reads an all-zero attr when size is 0
 * and faults on the NULL pointer otherwise. cilium/ebpf probes bpf() with
 * bpf(0, NULL, 0); the call must fail while the caller keeps running. */
static int check_null_attr(void)
{
	errno = 0;
	long ret = syscall(__NR_bpf, BPF_MAP_CREATE, NULL, 0);
	printf("zero_size_ret=%ld\n", ret);
	printf("zero_size_errno=%d\n", errno);
	errno = 0;
	ret = syscall(__NR_bpf, BPF_MAP_LOOKUP_ELEM, NULL,
		      sizeof(union bpf_attr));
	printf("sized_ret=%ld\n", ret);
	printf("sized_errno=%d\n", errno);
	return 0;
}

/* A write-only map must reject an fd-based read with EPERM, not ENOENT: the
 * backend knows why the lookup failed and the syscall layer must not
 * overwrite that. */
static int check_lookup_errno(void)
{
	int fd = map_create(BPF_MAP_TYPE_LRU_HASH, sizeof(unsigned int),
			    sizeof(unsigned long long), 16, BPF_F_WRONLY);
	if (fd < 0) {
		printf("create_ok=0 create_errno=%d\n", errno);
		return 0;
	}
	unsigned int key = 7;
	unsigned long long value = 0x1122334455667788ULL;
	if (map_update(fd, &key, &value, BPF_ANY) != 0) {
		printf("update_ok=0 update_errno=%d\n", errno);
		return 0;
	}
	unsigned long long out = 0;
	errno = 0;
	int ret = map_lookup(fd, &key, &out);
	printf("lookup_ret=%d\n", ret);
	printf("lookup_errno=%d\n", errno);

	/* An absent key on an unrestricted map still reports ENOENT, so the
	 * EPERM above is the backend's own verdict and not a blanket one. */
	int normal_fd = map_create(BPF_MAP_TYPE_LRU_HASH, sizeof(unsigned int),
				   sizeof(unsigned long long), 16, 0);
	if (normal_fd < 0) {
		printf("normal_create_ok=0 normal_create_errno=%d\n", errno);
		return 0;
	}
	unsigned int absent_key = 99;
	errno = 0;
	ret = map_lookup(normal_fd, &absent_key, &out);
	printf("missing_ret=%d\n", ret);
	printf("missing_errno=%d\n", errno);
	return 0;
}

/* Keyed lookup-and-delete on a hash map: the value comes back, the entry is
 * gone, and a second call reports ENOENT. */
static int check_lookup_and_delete(void)
{
	int fd = map_create(BPF_MAP_TYPE_HASH, sizeof(unsigned int),
			    sizeof(unsigned long long), 16, 0);
	if (fd < 0) {
		printf("create_ok=0 create_errno=%d\n", errno);
		return 0;
	}
	unsigned int key = 1;
	unsigned long long value = 0xaabbccddeeff0011ULL;
	if (map_update(fd, &key, &value, BPF_ANY) != 0) {
		printf("update_ok=0 update_errno=%d\n", errno);
		return 0;
	}
	unsigned long long out = 0;
	errno = 0;
	int ret = map_lookup_and_delete(fd, &key, &out);
	printf("hash_ret=%d\n", ret);
	printf("hash_errno=%d\n", errno);
	printf("hash_value=%#llx\n", out);

	unsigned long long after = 0;
	errno = 0;
	ret = map_lookup(fd, &key, &after);
	printf("after_ret=%d\n", ret);
	printf("after_errno=%d\n", errno);

	errno = 0;
	ret = map_lookup_and_delete(fd, &key, &out);
	printf("again_ret=%d\n", ret);
	printf("again_errno=%d\n", errno);
	return 0;
}

/* Queue maps keep the keyless pop behavior. */
static int check_queue_pop(void)
{
	int fd = map_create(BPF_MAP_TYPE_QUEUE, 0, sizeof(unsigned long long),
			    16, 0);
	if (fd < 0) {
		printf("queue_create_ok=0 queue_create_errno=%d\n", errno);
		return 0;
	}
	unsigned long long value = 0x0123456789abcdefULL;
	if (map_update(fd, NULL, &value, BPF_ANY) != 0) {
		printf("queue_push_ok=0 queue_push_errno=%d\n", errno);
		return 0;
	}
	unsigned long long out = 0;
	errno = 0;
	int ret = map_lookup_and_delete(fd, NULL, &out);
	printf("queue_ret=%d\n", ret);
	printf("queue_errno=%d\n", errno);
	printf("queue_value=%#llx\n", out);
	errno = 0;
	ret = map_lookup_and_delete(fd, NULL, &out);
	printf("queue_empty_ret=%d\n", ret);
	printf("queue_empty_errno=%d\n", errno);
	return 0;
}

/* A loaded program keeps the maps its instructions reference alive, so a
 * loader may close its own map fd right after BPF_PROG_LOAD. The map slot must
 * not be handed out again until the program is closed. */
static int check_map_held_by_prog(void)
{
	int map_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				sizeof(unsigned long long), 1, 0);
	if (map_fd < 0) {
		printf("create_ok=0 create_errno=%d\n", errno);
		return 0;
	}
	struct bpf_insn insns[4];
	memset(insns, 0, sizeof(insns));
	insns[0].code = BPF_LD | BPF_DW | BPF_IMM;
	insns[0].dst_reg = BPF_REG_1;
	insns[0].src_reg = BPF_PSEUDO_MAP_FD;
	insns[0].imm = map_fd;
	insns[2].code = BPF_ALU64 | BPF_MOV | BPF_K;
	insns[3].code = BPF_JMP | BPF_EXIT;
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.prog_type = BPF_PROG_TYPE_KPROBE;
	attr.insns = (unsigned long long)(unsigned long)insns;
	attr.insn_cnt = 4;
	attr.license = (unsigned long long)(unsigned long)"GPL";
	int prog_fd = bpf_call(BPF_PROG_LOAD, &attr);
	if (prog_fd < 0) {
		printf("load_ok=0 load_errno=%d\n", errno);
		return 0;
	}
	printf("close_map_ret=%d\n", close(map_fd));
	errno = 0;
	int again = close(map_fd);
	printf("close_again_ret=%d\n", again);
	printf("close_again_errno=%d\n", errno);
	int held_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				 sizeof(unsigned long long), 1, 0);
	printf("reused_while_held=%d\n", held_fd == map_fd);
	printf("close_prog_ret=%d\n", close(prog_fd));
	int freed_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				  sizeof(unsigned long long), 1, 0);
	printf("reused_after_prog_close=%d\n", freed_fd == map_fd);
	return 0;
}

/* An inner map that a program reaches only through an outer map entry stays
 * alive after the loader closes every fd it holds: the program keeps the
 * outer map, and the outer map keeps its inner map, as in the kernel. The
 * program looks up outer[0], then inner[0], and returns the stored value. */
static int check_inner_map_held_by_prog(void)
{
	unsigned int key = 0;
	unsigned long long stored = 42;
	int inner_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				  sizeof(unsigned long long), 1, 0);
	int outer_fd = map_create(BPF_MAP_TYPE_ARRAY_OF_MAPS,
				  sizeof(unsigned int), sizeof(unsigned int), 1,
				  0);
	if (inner_fd < 0 || outer_fd < 0) {
		printf("create_ok=0 create_errno=%d\n", errno);
		return 0;
	}
	printf("inner_update_ret=%d\n",
	       map_update(inner_fd, &key, &stored, BPF_ANY));
	printf("outer_update_ret=%d\n",
	       map_update(outer_fd, &key, &inner_fd, BPF_ANY));
	struct bpf_insn insns[16];
	memset(insns, 0, sizeof(insns));
	/* r1 = outer map */
	insns[0].code = BPF_LD | BPF_DW | BPF_IMM;
	insns[0].dst_reg = BPF_REG_1;
	insns[0].src_reg = BPF_PSEUDO_MAP_FD;
	insns[0].imm = outer_fd;
	/* *(u32 *)(r10 - 4) = 0; r2 = r10 - 4 */
	insns[2].code = BPF_ST | BPF_MEM | BPF_W;
	insns[2].dst_reg = BPF_REG_10;
	insns[2].off = -4;
	insns[3].code = BPF_ALU64 | BPF_MOV | BPF_X;
	insns[3].dst_reg = BPF_REG_2;
	insns[3].src_reg = BPF_REG_10;
	insns[4].code = BPF_ALU64 | BPF_ADD | BPF_K;
	insns[4].dst_reg = BPF_REG_2;
	insns[4].imm = -4;
	/* r0 = inner map, or goto miss */
	insns[5].code = BPF_JMP | BPF_CALL;
	insns[5].imm = BPF_FUNC_map_lookup_elem;
	insns[6].code = BPF_JMP | BPF_JEQ | BPF_K;
	insns[6].dst_reg = BPF_REG_0;
	insns[6].off = 7;
	/* r0 = &inner[0], or goto miss */
	insns[7].code = BPF_ALU64 | BPF_MOV | BPF_X;
	insns[7].dst_reg = BPF_REG_1;
	insns[7].src_reg = BPF_REG_0;
	insns[8].code = BPF_ALU64 | BPF_MOV | BPF_X;
	insns[8].dst_reg = BPF_REG_2;
	insns[8].src_reg = BPF_REG_10;
	insns[9].code = BPF_ALU64 | BPF_ADD | BPF_K;
	insns[9].dst_reg = BPF_REG_2;
	insns[9].imm = -4;
	insns[10].code = BPF_JMP | BPF_CALL;
	insns[10].imm = BPF_FUNC_map_lookup_elem;
	insns[11].code = BPF_JMP | BPF_JEQ | BPF_K;
	insns[11].dst_reg = BPF_REG_0;
	insns[11].off = 2;
	/* return inner[0] */
	insns[12].code = BPF_LDX | BPF_MEM | BPF_DW;
	insns[12].dst_reg = BPF_REG_0;
	insns[12].src_reg = BPF_REG_0;
	insns[13].code = BPF_JMP | BPF_EXIT;
	/* miss: return 0xffff */
	insns[14].code = BPF_ALU64 | BPF_MOV | BPF_K;
	insns[14].dst_reg = BPF_REG_0;
	insns[14].imm = 0xffff;
	insns[15].code = BPF_JMP | BPF_EXIT;
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.prog_type = BPF_PROG_TYPE_KPROBE;
	attr.insns = (unsigned long long)(unsigned long)insns;
	attr.insn_cnt = 16;
	attr.license = (unsigned long long)(unsigned long)"GPL";
	int prog_fd = bpf_call(BPF_PROG_LOAD, &attr);
	if (prog_fd < 0) {
		printf("load_ok=0 load_errno=%d\n", errno);
		return 0;
	}
	printf("close_inner_ret=%d\n", close(inner_fd));
	printf("close_outer_ret=%d\n", close(outer_fd));
	/* A new map may take the inner map's closed fd number, but not the
	 * outer map that the program still holds; the program must still find
	 * the original inner map through the outer map's own reference. */
	unsigned long long other_value = 7;
	int other_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				  sizeof(unsigned long long), 1, 0);
	printf("reused_outer=%d\n", other_fd == outer_fd);
	printf("other_update_ret=%d\n",
	       map_update(other_fd, &key, &other_value, BPF_ANY));
	unsigned long long ctx[16];
	memset(ctx, 0, sizeof(ctx));
	memset(&attr, 0, sizeof(attr));
	attr.test.prog_fd = prog_fd;
	attr.test.ctx_in = (unsigned long long)(unsigned long)ctx;
	attr.test.ctx_size_in = sizeof(ctx);
	printf("run_ret=%d\n", bpf_call(BPF_PROG_TEST_RUN, &attr));
	printf("run_retval=%u\n", attr.test.retval);
	return 0;
}

/* The batch calls cilium/ebpf relies on: BPF_MAP_UPDATE_BATCH (also its
 * probe for batch support) and BPF_MAP_LOOKUP_AND_DELETE_BATCH draining a hash
 * map in two rounds. count reports the processed elements, and the round that
 * runs out of elements fails with ENOENT. */
static int check_batch(void)
{
	int fd = map_create(BPF_MAP_TYPE_HASH, sizeof(unsigned int),
			    sizeof(unsigned long long), 8, 0);
	if (fd < 0) {
		printf("create_ok=0 create_errno=%d\n", errno);
		return 0;
	}
	unsigned int keys[4] = { 1, 2, 3, 4 };
	unsigned long long values[4] = { 10, 20, 30, 40 };
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.batch.map_fd = fd;
	attr.batch.keys = (unsigned long long)(unsigned long)keys;
	attr.batch.values = (unsigned long long)(unsigned long)values;
	attr.batch.count = 4;
	/* cilium/ebpf callers put BPF_NOEXIST here (BatchOptions.Flags); the
	 * kernel's update batch leaves batch.flags unchecked. */
	attr.batch.flags = BPF_NOEXIST;
	errno = 0;
	int ret = bpf_call(BPF_MAP_UPDATE_BATCH, &attr);
	printf("update_ret=%d\n", ret);
	printf("update_count=%u\n", attr.batch.count);

	unsigned int out_keys[8];
	unsigned long long out_values[8];
	unsigned int drained = 0, pairs_ok = 1;
	for (int round = 0; round < 2; round++) {
		memset(&attr, 0, sizeof(attr));
		attr.batch.map_fd = fd;
		attr.batch.keys =
			(unsigned long long)(unsigned long)(out_keys + drained);
		attr.batch.values =
			(unsigned long long)(unsigned long)(out_values + drained);
		attr.batch.count = round == 0 ? 3 : 8;
		errno = 0;
		ret = bpf_call(BPF_MAP_LOOKUP_AND_DELETE_BATCH, &attr);
		printf("drain%d_ret=%d\n", round, ret);
		printf("drain%d_errno=%d\n", round, ret == 0 ? 0 : errno);
		printf("drain%d_count=%u\n", round, attr.batch.count);
		drained += attr.batch.count;
	}
	for (unsigned int i = 0; i < drained; i++)
		pairs_ok &= out_values[i] == out_keys[i] * 10ULL;
	printf("pairs_ok=%u\n", pairs_ok);
	unsigned long long left = 0;
	errno = 0;
	ret = map_lookup(fd, &keys[0], &left);
	printf("after_ret=%d\n", ret);
	printf("after_errno=%d\n", errno);

	/* Null buffers with a non-zero count fail with EFAULT, not a crash. */
	memset(&attr, 0, sizeof(attr));
	attr.batch.map_fd = fd;
	attr.batch.count = 1;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_AND_DELETE_BATCH, &attr);
	printf("null_ret=%d\n", ret);
	printf("null_errno=%d\n", ret == 0 ? 0 : errno);

	/* A map type that cannot drain reports its error instead of success. */
	int array_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				  sizeof(unsigned long long), 2, 0);
	unsigned int a_key = 0;
	unsigned long long a_value = 0;
	memset(&attr, 0, sizeof(attr));
	attr.batch.map_fd = array_fd;
	attr.batch.keys = (unsigned long long)(unsigned long)&a_key;
	attr.batch.values = (unsigned long long)(unsigned long)&a_value;
	attr.batch.count = 1;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_AND_DELETE_BATCH, &attr);
	printf("array_ret=%d\n", ret);
	printf("array_errno=%d\n", ret == 0 ? 0 : errno);
	printf("array_count=%u\n", attr.batch.count);

	/* BPF_MAP_DELETE_BATCH: values=NULL, partial ENOENT stop, and LPM_TRIE. */
	attr = (union bpf_attr){ .batch = { .map_fd = fd,
					    .keys = (unsigned long)keys,
					    .values = (unsigned long)values,
					    .count = 4 } };
	(void)bpf_call(BPF_MAP_UPDATE_BATCH, &attr);
	attr = (union bpf_attr){ .batch = { .map_fd = fd,
					    .keys = (unsigned long)keys,
					    .count = 2,
					    .flags = 1 } };
	ret = bpf_call(BPF_MAP_DELETE_BATCH, &attr);
	printf("del_ret=%d\ndel_count=%u\n", ret, attr.batch.count);

	unsigned int partial[3] = { 3, 99, 4 };
	attr = (union bpf_attr){ .batch = { .map_fd = fd,
					    .keys = (unsigned long)partial,
					    .count = 3 } };
	errno = 0;
	ret = bpf_call(BPF_MAP_DELETE_BATCH, &attr);
	printf("del_part_ret=%d\ndel_part_errno=%d\ndel_part_count=%u\n",
	       ret, ret == 0 ? 0 : errno, attr.batch.count);

	int lpm_fd = map_create(BPF_MAP_TYPE_LPM_TRIE, sizeof(unsigned long long),
				sizeof(unsigned long long), 8, BPF_F_NO_PREALLOC);
	unsigned long long lpm_keys[2] = { 0, 1 };
	attr = (union bpf_attr){ .batch = { .map_fd = lpm_fd,
					    .keys = (unsigned long)lpm_keys,
					    .values = (unsigned long)values,
					    .count = 2 } };
	(void)bpf_call(BPF_MAP_UPDATE_BATCH, &attr);
	attr.batch.values = 0;
	ret = bpf_call(BPF_MAP_DELETE_BATCH, &attr);
	printf("lpm_del_ret=%d\nlpm_del_count=%u\n", ret, attr.batch.count);
	/* BPF_MAP_LOOKUP_BATCH is non-destructive: the first page returns its
	 * count and the resume key in out_batch; continuing past the last
	 * element still returns the final partial batch in count and ENOENT. */
	int lb_fd = map_create(BPF_MAP_TYPE_HASH, sizeof(unsigned int),
			       sizeof(unsigned long long), 4, 0);
	for (unsigned int k = 1; k <= 3; k++) {
		unsigned long long lv = k * 100ULL;
		map_update(lb_fd, &k, &lv, 0);
	}
	unsigned int lb_keys[4] = { 0 }, lb_cursor = 0;
	unsigned long long lb_vals[4] = { 0 };
	memset(&attr, 0, sizeof(attr));
	attr.batch.map_fd = lb_fd;
	attr.batch.keys = (unsigned long)lb_keys;
	attr.batch.values = (unsigned long)lb_vals;
	attr.batch.out_batch = (unsigned long)&lb_cursor;
	attr.batch.count = 2;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_BATCH, &attr);
	printf("lookup0_ret=%d\nlookup0_count=%u\n", ret, attr.batch.count);
	attr.batch.in_batch = (unsigned long)&lb_cursor;
	attr.batch.keys = (unsigned long)(lb_keys + 2);
	attr.batch.values = (unsigned long)(lb_vals + 2);
	attr.batch.count = 4;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_BATCH, &attr);
	printf("lookup1_ret=%d\nlookup1_errno=%d\nlookup1_count=%u\n",
	       ret, ret == 0 ? 0 : errno, attr.batch.count);
	unsigned int lookup_pairs = 0;
	for (unsigned int i = 0; i < 3; i++)
		lookup_pairs += lb_vals[i] == lb_keys[i] * 100ULL;
	printf("lookup_pairs=%u\n", lookup_pairs);
	/* A NULL out_batch fails with EFAULT after the page is copied. */
	attr.batch.in_batch = 0;
	attr.batch.out_batch = 0;
	attr.batch.count = 2;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_BATCH, &attr);
	printf("lookup_nullout_ret=%d\nlookup_nullout_errno=%d\n", ret,
	       ret == 0 ? 0 : errno);
	return 0;
}

static int check_map_flags_all(void)
{
	unsigned int key = 3, next_key = 0;
	unsigned long long value = 0x123456789abcdef0ULL, out = 0;

	/* Default fixed-size hash map */
	int hash_ro = map_create(BPF_MAP_TYPE_HASH, sizeof(key), sizeof(value),
				 16, BPF_F_RDONLY);
	int hash_wo = map_create(BPF_MAP_TYPE_HASH, sizeof(key), sizeof(value),
				 16, BPF_F_WRONLY);
	if (hash_ro < 0 || hash_wo < 0) {
		printf("hash_create_ok=0 errno=%d\n", errno);
		return 0;
	}
	errno = 0;
	printf("hash_ro_update_ret=%d\n",
	       map_update(hash_ro, &key, &value, BPF_ANY));
	printf("hash_ro_update_errno=%d\n", errno);
	errno = 0;
	printf("hash_ro_delete_ret=%d\n", map_delete(hash_ro, &key));
	printf("hash_ro_delete_errno=%d\n", errno);
	errno = 0;
	printf("hash_ro_lad_ret=%d\n",
	       map_lookup_and_delete(hash_ro, &key, &out));
	printf("hash_ro_lad_errno=%d\n", errno);
	errno = 0;
	printf("hash_ro_lookup_ret=%d\n", map_lookup(hash_ro, &key, &out));
	printf("hash_ro_lookup_errno=%d\n", errno);

	printf("hash_wo_update_ret=%d\n",
	       map_update(hash_wo, &key, &value, BPF_ANY));
	errno = 0;
	printf("hash_wo_lookup_ret=%d\n", map_lookup(hash_wo, &key, &out));
	printf("hash_wo_lookup_errno=%d\n", errno);
	errno = 0;
	printf("hash_wo_next_ret=%d\n",
	       map_get_next_key(hash_wo, NULL, &next_key));
	printf("hash_wo_next_errno=%d\n", errno);
	errno = 0;
	printf("hash_wo_lad_ret=%d\n",
	       map_lookup_and_delete(hash_wo, &key, &out));
	printf("hash_wo_lad_errno=%d\n", errno);
	printf("hash_wo_exist_ret=%d\n",
	       map_update(hash_wo, &key, &value, BPF_EXIST));

	/* Array map */
	int arr_ro = map_create(BPF_MAP_TYPE_ARRAY, sizeof(key), sizeof(value),
				4, BPF_F_RDONLY);
	int arr_wo = map_create(BPF_MAP_TYPE_ARRAY, sizeof(key), sizeof(value),
				4, BPF_F_WRONLY);
	if (arr_ro < 0 || arr_wo < 0) {
		printf("arr_create_ok=0 errno=%d\n", errno);
		return 0;
	}
	errno = 0;
	printf("arr_ro_update_ret=%d\n",
	       map_update(arr_ro, &key, &value, BPF_ANY));
	printf("arr_ro_update_errno=%d\n", errno);
	printf("arr_ro_lookup_ret=%d\n", map_lookup(arr_ro, &key, &out));
	printf("arr_wo_update_ret=%d\n",
	       map_update(arr_wo, &key, &value, BPF_ANY));
	errno = 0;
	printf("arr_wo_lookup_ret=%d\n", map_lookup(arr_wo, &key, &out));
	printf("arr_wo_lookup_errno=%d\n", errno);

	/* Queue map */
	int q_ro = map_create(BPF_MAP_TYPE_QUEUE, 0, sizeof(value), 4,
			      BPF_F_RDONLY);
	int q_wo = map_create(BPF_MAP_TYPE_QUEUE, 0, sizeof(value), 4,
			      BPF_F_WRONLY);
	if (q_ro < 0 || q_wo < 0) {
		printf("q_create_ok=0 errno=%d\n", errno);
		return 0;
	}
	errno = 0;
	printf("q_ro_update_ret=%d\n", map_update(q_ro, NULL, &value, BPF_ANY));
	printf("q_ro_update_errno=%d\n", errno);
	errno = 0;
	printf("q_ro_lad_ret=%d\n", map_lookup_and_delete(q_ro, NULL, &out));
	printf("q_ro_lad_errno=%d\n", errno);
	printf("q_wo_update_ret=%d\n", map_update(q_wo, NULL, &value, BPF_ANY));
	errno = 0;
	printf("q_wo_lookup_ret=%d\n", map_lookup(q_wo, NULL, &out));
	printf("q_wo_lookup_errno=%d\n", errno);
	errno = 0;
	printf("q_wo_lad_ret=%d\n", map_lookup_and_delete(q_wo, NULL, &out));
	printf("q_wo_lad_errno=%d\n", errno);

	/* Map-in-map RDONLY must reject before inner-fd lookup/dup */
	int mim_ro = map_create(BPF_MAP_TYPE_ARRAY_OF_MAPS, sizeof(unsigned int),
				sizeof(unsigned int), 2, BPF_F_RDONLY);
	if (mim_ro < 0) {
		printf("mim_create_ok=0 errno=%d\n", errno);
		return 0;
	}
	unsigned int outer_key = 0;
	int bogus_inner_fd = 99999;
	errno = 0;
	printf("mim_ro_update_ret=%d\n",
	       map_update(mim_ro, &outer_key, &bogus_inner_fd, BPF_ANY));
	printf("mim_ro_update_errno=%d\n", errno);
	return 0;
}

static int check_perf_set_bpf(void)
{
	struct bpf_insn insns[] = {
		{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .dst_reg = BPF_REG_0 },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	union bpf_attr program = {0};
	program.prog_type = BPF_PROG_TYPE_PERF_EVENT;
	program.insns = (unsigned long long)(unsigned long)insns;
	program.insn_cnt = 2;
	program.license = (unsigned long long)(unsigned long)"GPL";
	int prog = bpf_call(BPF_PROG_LOAD, &program);
	if (prog < 0)
		return 2;
	struct perf_event_attr clock = {0};
	clock.size = sizeof(clock);
	clock.type = PERF_TYPE_SOFTWARE;
	clock.config = PERF_COUNT_SW_CPU_CLOCK;
	clock.sample_period = 10000000;
	clock.disabled = 1;
	int event = syscall(__NR_perf_event_open, &clock, -1, 0, -1, 0);
	if (event < 0)
		return 3;
	printf("set_bpf_ret=%d\n", ioctl(event, PERF_EVENT_IOC_SET_BPF, prog));
	close(event);
	close(prog);
	return 0;
}

static int load_kprobe(struct bpf_insn *insns, unsigned int cnt)
{
	union bpf_attr program;
	memset(&program, 0, sizeof(program));
	program.prog_type = BPF_PROG_TYPE_KPROBE;
	program.insns = (unsigned long long)(unsigned long)insns;
	program.insn_cnt = cnt;
	program.license = (unsigned long long)(unsigned long)"GPL";
	errno = 0;
	return bpf_call(BPF_PROG_LOAD, &program);
}

/* libbpf loads kprobe, uprobe and USDT programs as BPF_PROG_TYPE_KPROBE. */
static int check_kprobe_verifier(void)
{
	struct bpf_insn good[] = {
		/* r0 = *(u64 *)(r1 + 8); r0 = 0; exit */
		{ .code = BPF_LDX | BPF_MEM | BPF_DW, .dst_reg = BPF_REG_0,
		  .src_reg = BPF_REG_1, .off = 8 },
		{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .dst_reg = BPF_REG_0 },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	struct bpf_insn bad[] = {
		/* r1 = 0xdeadbeef ll; r0 = *(u64 *)(r1 + 0); exit */
		{ .code = BPF_LD | BPF_IMM | BPF_DW, .dst_reg = BPF_REG_1,
		  .imm = (int)0xdeadbeef },
		{ 0 },
		{ .code = BPF_LDX | BPF_MEM | BPF_DW, .dst_reg = BPF_REG_0,
		  .src_reg = BPF_REG_1 },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	int good_fd = load_kprobe(good, 3);
	printf("kprobe_good_ok=%d\n", good_fd >= 0);
	int bad_fd = load_kprobe(bad, 4);
	printf("kprobe_bad_ret=%d\n", bad_fd < 0 ? -1 : 0);
	printf("kprobe_bad_errno=%d\n", bad_fd < 0 ? errno : 0);

	/* libbpf creates a map, dup3()s it onto a reserved fd and closes the
	 * original; the program then refers to the reserved fd. */
	int map_fd = map_create(BPF_MAP_TYPE_ARRAY, 4, 8, 1, 0);
	int reserved = open("/dev/null", O_RDONLY | O_CLOEXEC);
	int dup_fd = (int)syscall(__NR_dup3, map_fd, reserved, O_CLOEXEC);
	if (map_fd < 0 || reserved < 0 || dup_fd != reserved)
		return 2;
	close(map_fd);
	struct bpf_insn lookup[] = {
		/* *(u32 *)(r10 - 4) = 0; r2 = r10 - 4; r1 = map; call 1;
		 * r0 = 0; exit */
		{ .code = BPF_ST | BPF_MEM | BPF_W, .dst_reg = BPF_REG_10,
		  .off = -4 },
		{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = BPF_REG_2,
		  .src_reg = BPF_REG_10 },
		{ .code = BPF_ALU64 | BPF_ADD | BPF_K, .dst_reg = BPF_REG_2,
		  .imm = -4 },
		{ .code = BPF_LD | BPF_IMM | BPF_DW, .dst_reg = BPF_REG_1,
		  .src_reg = BPF_PSEUDO_MAP_FD, .imm = dup_fd },
		{ 0 },
		{ .code = BPF_JMP | BPF_CALL, .imm = BPF_FUNC_map_lookup_elem },
		{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .dst_reg = BPF_REG_0 },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	printf("kprobe_dup_map_ok=%d\n", load_kprobe(lookup, 8) >= 0);
	return 0;
}

/* An outer map keeps its inner maps while any dup()ed outer fd is open. */
static int check_map_in_map_dup_close(void)
{
	alarm(5);
	int inner = map_create(BPF_MAP_TYPE_ARRAY, 4, 8, 2, 0);
	union bpf_attr attr;
	memset(&attr, 0, sizeof(attr));
	attr.map_type = BPF_MAP_TYPE_ARRAY_OF_MAPS;
	attr.key_size = 4;
	attr.value_size = 4;
	attr.max_entries = 1;
	attr.inner_map_fd = inner;
	int outer = bpf_call(BPF_MAP_CREATE, &attr);
	if (inner < 0 || outer < 0)
		return 2;
	unsigned int outer_key = 0, inner_key = 1;
	unsigned long long value = 42, out = 0;
	if (map_update(inner, &inner_key, &value, BPF_ANY) != 0 ||
	    map_update(outer, &outer_key, &inner, BPF_ANY) != 0)
		return 3;
	close(inner);
	int alias = (int)syscall(__NR_fcntl, outer, F_DUPFD_CLOEXEC, 0);
	if (alias < 0)
		return 4;
	close(outer);
	int stored = -1;
	printf("alias_lookup_ret=%d\n", map_lookup(alias, &outer_key, &stored));
	printf("inner_lookup_ret=%d\n", map_lookup(stored, &inner_key, &out));
	printf("inner_value=%llu\n", out);
	printf("last_close_ret=%d\n", close(alias));
	printf("after_last_close_ret=%d\n",
	       map_lookup(stored, &inner_key, &out));
	return 0;
}

static int check_array_mmap(void)
{
	const int types[] = { BPF_MAP_TYPE_ARRAY, BPF_MAP_TYPE_PERCPU_ARRAY,
			      BPF_MAP_TYPE_PROG_ARRAY, BPF_MAP_TYPE_PERF_EVENT_ARRAY,
			      BPF_MAP_TYPE_ARRAY_OF_MAPS };
	for (unsigned i = 0; i < sizeof(types) / sizeof(types[0]); ++i) {
		int fd = map_create(types[i], 4, 4, 1, 0);
		if (fd < 0)
			return 2;
		void *p = mmap(NULL, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
		if (types[i] == BPF_MAP_TYPE_ARRAY) {
			if (p == MAP_FAILED || munmap(p, 4096))
				return 3;
		} else if (p != MAP_FAILED || errno != EACCES) {
			printf("unexpected_type=%d\n", types[i]);
			return 4;
		}
		close(fd);
	}
	return 0;
}

struct first_update {
	pthread_barrier_t *start;
	int outer, inner, key, error;
};

static void *update_outer(void *arg)
{
	struct first_update *u = arg;
	pthread_barrier_wait(u->start);
	if (map_update(u->outer, &u->key, &u->inner, BPF_ANY))
		u->error = errno;
	return NULL;
}

static int check_first_updates(void)
{
	enum { count = 8 };
	pthread_barrier_t start;
	pthread_t threads[count];
	struct first_update updates[count];
	int owned[count], busy = 0;
	int inner = map_create(BPF_MAP_TYPE_ARRAY, 4, 4, 1, 0);
	int outer = map_create(BPF_MAP_TYPE_ARRAY_OF_MAPS, 4, 4, count, 0);
	if (inner < 0 || outer < 0 || pthread_barrier_init(&start, NULL, count))
		return 2;
	for (int i = 0; i < count; ++i) {
		updates[i] = (struct first_update){ &start, outer, inner, i, 0 };
		if (pthread_create(&threads[i], NULL, update_outer, &updates[i]))
			return 3;
	}
	for (int i = 0; i < count; ++i) {
		if (pthread_join(threads[i], NULL))
			return 4;
		busy += updates[i].error == EBUSY;
	}
	pthread_barrier_destroy(&start);
	printf("busy=%d\n", busy);
	for (int i = 0; i < count; ++i) {
		if (updates[i].error || map_lookup(outer, &i, &owned[i]) ||
		    owned[i] == inner || fcntl(owned[i], F_GETFD) < 0)
			return 5;
	}
	if (close(outer))
		return 6;
	for (int i = 0; i < count; ++i) {
		if (fcntl(owned[i], F_GETFD) != -1 || errno != EBADF)
			return 7;
	}
	return close(inner);
}

static int check_socket_owner(void)
{
	int sock = socket(AF_UNIX, SOCK_DGRAM, 0);
	if (sock < 0)
		return 2;
	/* An inherited process group may be outside our PID namespace. */
	if (getpgrp() == 0 && setpgid(0, 0))
		return 3;
	const int owner = -getpgrp();
	if (fcntl(sock, F_SETOWN, owner))
		return 4;
	errno = 0;
	if (fcntl(sock, F_GETOWN) != owner || errno)
		return 5;
	errno = 0;
	if (fcntl64(sock, F_GETOWN) != owner || errno)
		return 6;
	return close(sock);
}

int main(int argc, char **argv)
{
	if (argc != 2) {
		return 64;
	}
	if (strcmp(argv[1], "array-mmap") == 0)
		return check_array_mmap();
	if (strcmp(argv[1], "first-updates") == 0)
		return check_first_updates();
	if (strcmp(argv[1], "socket-owner") == 0)
		return check_socket_owner();
	if (strcmp(argv[1], "perf-set-bpf") == 0) {
		return check_perf_set_bpf();
	}
	if (strcmp(argv[1], "null-attr") == 0) {
		return check_null_attr();
	}
	if (strcmp(argv[1], "lookup-errno") == 0) {
		return check_lookup_errno();
	}
	if (strcmp(argv[1], "lookup-and-delete") == 0) {
		return check_lookup_and_delete();
	}
	if (strcmp(argv[1], "queue-pop") == 0) {
		return check_queue_pop();
	}
	if (strcmp(argv[1], "map-held-by-prog") == 0) {
		return check_map_held_by_prog();
	}
	if (strcmp(argv[1], "inner-map-held-by-prog") == 0) {
		return check_inner_map_held_by_prog();
	}
	if (strcmp(argv[1], "batch") == 0) {
		return check_batch();
	}
	if (strcmp(argv[1], "map-flags-all") == 0) {
		return check_map_flags_all();
	}
	if (strcmp(argv[1], "kprobe-verifier") == 0) {
		return check_kprobe_verifier();
	}
	if (strcmp(argv[1], "map-in-map-dup-close") == 0) {
		return check_map_in_map_dup_close();
	}
	return 64;
}