/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 *
 * Drives the intercepted bpf() syscall (LD_PRELOAD of bpftime-syscall-server)
 * to observe the errno and key handling of BPF_MAP_LOOKUP_ELEM and
 * BPF_MAP_LOOKUP_AND_DELETE_ELEM from a real caller. Check errno before any logging.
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
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define CHECK(expr) do { \
	if (!(expr)) { \
		fprintf(stderr, "%s:%d: %s (errno %d)\n", __func__, __LINE__, #expr, errno); \
		return 1; \
	} \
} while (0)

static int bpf_call(int cmd, union bpf_attr *attr)
{
	return (int)syscall(__NR_bpf, cmd, attr, sizeof(*attr));
}

static int map_create(int type, unsigned int key_size,
		      unsigned int value_size, unsigned int max_entries,
		      unsigned int flags)
{
	union bpf_attr attr = { 0 };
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
	union bpf_attr attr = { 0 };
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.value = (unsigned long long)(unsigned long)value;
	attr.flags = flags;
	return bpf_call(BPF_MAP_UPDATE_ELEM, &attr);
}

static int map_lookup(int fd, const void *key, void *value)
{
	union bpf_attr attr = { 0 };
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.value = (unsigned long long)(unsigned long)value;
	return bpf_call(BPF_MAP_LOOKUP_ELEM, &attr);
}

static int map_lookup_and_delete(int fd, const void *key, void *value)
{
	union bpf_attr attr = { 0 };
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.value = (unsigned long long)(unsigned long)value;
	return bpf_call(BPF_MAP_LOOKUP_AND_DELETE_ELEM, &attr);
}

static int map_delete(int fd, const void *key)
{
	union bpf_attr attr = { 0 };
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	return bpf_call(BPF_MAP_DELETE_ELEM, &attr);
}

static int map_get_next_key(int fd, const void *key, void *next_key)
{
	union bpf_attr attr = { 0 };
	attr.map_fd = fd;
	attr.key = (unsigned long long)(unsigned long)key;
	attr.next_key = (unsigned long long)(unsigned long)next_key;
	return bpf_call(BPF_MAP_GET_NEXT_KEY, &attr);
}

/* Exercise the shipped preload library without exporting GPU hooks from
 * the test executable. Only the CUDA build provides the poll entry point. */
typedef void (*gpu_emit_fn)(const void *, uint64_t, void *);
extern int bpftime_syscall_server__poll_gpu_ringbuf_map(int, void *, gpu_emit_fn)
	__attribute__((weak));

static void count_record(const void *data, uint64_t size, void *ctx)
{
	(void)data;
	(void)size;
	++*(int *)ctx;
}

static int check_gpu_maps(void)
{
	const uint64_t values[] = { 42, 43 };
	const uint32_t key = 0;
	for (int type = 1501; type <= 1504; ++type) {
		uint64_t out[2] = { 0 };
		uint32_t next = UINT32_MAX;
		int fd = map_create(type, sizeof(key), sizeof(*values), 2, 0);
		CHECK(fd >= 0);
		CHECK(map_update(fd, &key, values, BPF_ANY) == 0);
		CHECK(map_get_next_key(fd, NULL, &next) == 0 && next == key);
		CHECK(map_lookup(fd, &next, out) == 0);
		CHECK(out[0] == values[0]);
		CHECK(out[1] == (type == 1502 ? values[1] : 0));
		CHECK(close(fd) == 0);
	}
	int fd = map_create(1527, sizeof(key), sizeof(*values), 2, 0);
	int seen = 0;
	CHECK(fd >= 0 && bpftime_syscall_server__poll_gpu_ringbuf_map);
	CHECK(bpftime_syscall_server__poll_gpu_ringbuf_map(fd, &seen, count_record) == 0);
	CHECK(seen == 0);
	CHECK(close(fd) == 0);
	CHECK(bpftime_syscall_server__poll_gpu_ringbuf_map(fd, &seen, count_record) == -1);
	CHECK(errno == EBADF);
	return 0;
}

/* bpf(cmd, NULL, size): the kernel reads an all-zero attr when size is 0
 * and faults on the NULL pointer otherwise. cilium/ebpf probes bpf() with
 * bpf(0, NULL, 0); the call must fail while the caller keeps running. */
static int check_null_attr(void)
{
	errno = 0;
	long ret = syscall(__NR_bpf, BPF_MAP_CREATE, NULL, 0);
	CHECK(ret == -1 && errno == EINVAL);
	errno = 0;
	ret = syscall(__NR_bpf, BPF_MAP_LOOKUP_ELEM, NULL,
		      sizeof(union bpf_attr));
	CHECK(ret == -1 && errno == EFAULT);
	return 0;
}

/* A write-only map must reject an fd-based read with EPERM, not ENOENT: the
 * backend knows why the lookup failed and the syscall layer must not
 * overwrite that. */
static int check_lookup_errno(void)
{
	int fd = map_create(BPF_MAP_TYPE_LRU_HASH, sizeof(unsigned int),
			    sizeof(unsigned long long), 16, BPF_F_WRONLY);
	CHECK(fd >= 0);
	unsigned int key = 7;
	unsigned long long value = 0x1122334455667788ULL;
	CHECK(map_update(fd, &key, &value, BPF_ANY) == 0);
	unsigned long long out = 0;
	errno = 0;
	int ret = map_lookup(fd, &key, &out);
	CHECK(ret == -1 && errno == EPERM);

	/* An absent key on an unrestricted map still reports ENOENT, so the
	 * EPERM above is the backend's own verdict and not a blanket one. */
	int normal_fd = map_create(BPF_MAP_TYPE_LRU_HASH, sizeof(unsigned int),
				   sizeof(unsigned long long), 16, 0);
	CHECK(normal_fd >= 0);
	unsigned int absent_key = 99;
	errno = 0;
	ret = map_lookup(normal_fd, &absent_key, &out);
	CHECK(ret == -1 && errno == ENOENT);
	return 0;
}

/* Keyed lookup-and-delete on a hash map: the value comes back, the entry is
 * gone, and a second call reports ENOENT. */
static int check_lookup_and_delete(void)
{
	int fd = map_create(BPF_MAP_TYPE_HASH, sizeof(unsigned int),
			    sizeof(unsigned long long), 16, 0);
	CHECK(fd >= 0);
	unsigned int key = 1;
	unsigned long long value = 0xaabbccddeeff0011ULL;
	CHECK(map_update(fd, &key, &value, BPF_ANY) == 0);
	unsigned long long out = 0;
	errno = 0;
	int ret = map_lookup_and_delete(fd, &key, &out);
	CHECK(ret == 0);
	CHECK(out == value);

	unsigned long long after = 0;
	errno = 0;
	ret = map_lookup(fd, &key, &after);
	CHECK(ret == -1 && errno == ENOENT);

	errno = 0;
	ret = map_lookup_and_delete(fd, &key, &out);
	CHECK(ret == -1 && errno == ENOENT);
	return 0;
}

/* Queue maps keep the keyless pop behavior. */
static int check_queue_pop(void)
{
	int fd = map_create(BPF_MAP_TYPE_QUEUE, 0, sizeof(unsigned long long),
			    16, 0);
	CHECK(fd >= 0);
	unsigned long long value = 0x0123456789abcdefULL;
	CHECK(map_update(fd, NULL, &value, BPF_ANY) == 0);
	unsigned long long out = 0;
	errno = 0;
	int ret = map_lookup_and_delete(fd, NULL, &out);
	CHECK(ret == 0);
	CHECK(out == value);
	errno = 0;
	ret = map_lookup_and_delete(fd, NULL, &out);
	CHECK(ret == -1 && errno == ENOENT);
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

/* A loaded program keeps the maps its instructions reference alive, so a
 * loader may close its own map fd right after BPF_PROG_LOAD. The map slot must
 * not be handed out again until the program is closed. */
static int check_map_held_by_prog(void)
{
	int map_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				sizeof(unsigned long long), 1, 0);
	CHECK(map_fd >= 0);
	struct bpf_insn insns[] = {
		{ .code = BPF_LD | BPF_DW | BPF_IMM,
		  .dst_reg = BPF_REG_1, .src_reg = BPF_PSEUDO_MAP_FD, .imm = map_fd },
		{ 0 },
		{ .code = BPF_ALU64 | BPF_MOV | BPF_K },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	int prog_fd = load_kprobe(insns, sizeof(insns) / sizeof(*insns));
	CHECK(prog_fd >= 0);
	CHECK(close(map_fd) == 0);
	errno = 0;
	int again = close(map_fd);
	CHECK(again == -1 && errno == EBADF);
	int held_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				 sizeof(unsigned long long), 1, 0);
	CHECK(held_fd >= 0 && held_fd != map_fd);
	CHECK(close(prog_fd) == 0);
	int freed_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				  sizeof(unsigned long long), 1, 0);
	CHECK(freed_fd == map_fd);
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
	CHECK(inner_fd >= 0 && outer_fd >= 0);
	CHECK(map_update(inner_fd, &key, &stored, BPF_ANY) == 0);
	CHECK(map_update(outer_fd, &key, &inner_fd, BPF_ANY) == 0);
	struct bpf_insn insns[] = {
		{ .code = BPF_LD | BPF_DW | BPF_IMM,
		  .dst_reg = BPF_REG_1, .src_reg = BPF_PSEUDO_MAP_FD, .imm = outer_fd },
		{ 0 },
		/* Look up outer[0]. */
		{ .code = BPF_ST | BPF_MEM | BPF_W, .dst_reg = BPF_REG_10, .off = -4 },
		{ .code = BPF_ALU64 | BPF_MOV | BPF_X,
		  .dst_reg = BPF_REG_2, .src_reg = BPF_REG_10 },
		{ .code = BPF_ALU64 | BPF_ADD | BPF_K, .dst_reg = BPF_REG_2, .imm = -4 },
		{ .code = BPF_JMP | BPF_CALL, .imm = BPF_FUNC_map_lookup_elem },
		{ .code = BPF_JMP | BPF_JEQ | BPF_K, .off = 7 },
		/* Look up inner[0]. */
		{ .code = BPF_ALU64 | BPF_MOV | BPF_X, .dst_reg = BPF_REG_1 },
		{ .code = BPF_ALU64 | BPF_MOV | BPF_X,
		  .dst_reg = BPF_REG_2, .src_reg = BPF_REG_10 },
		{ .code = BPF_ALU64 | BPF_ADD | BPF_K, .dst_reg = BPF_REG_2, .imm = -4 },
		{ .code = BPF_JMP | BPF_CALL, .imm = BPF_FUNC_map_lookup_elem },
		{ .code = BPF_JMP | BPF_JEQ | BPF_K, .off = 2 },
		{ .code = BPF_LDX | BPF_MEM | BPF_DW },
		{ .code = BPF_JMP | BPF_EXIT },
		/* Return a sentinel on either miss. */
		{ .code = BPF_ALU64 | BPF_MOV | BPF_K, .imm = 0xffff },
		{ .code = BPF_JMP | BPF_EXIT },
	};
	int prog_fd = load_kprobe(insns, sizeof(insns) / sizeof(*insns));
	CHECK(prog_fd >= 0);
	CHECK(close(inner_fd) == 0);
	CHECK(close(outer_fd) == 0);
	/* A new map may take the inner map's closed fd number, but not the
	 * outer map that the program still holds; the program must still find
	 * the original inner map through the outer map's own reference. */
	unsigned long long other_value = 7;
	int other_fd = map_create(BPF_MAP_TYPE_ARRAY, sizeof(unsigned int),
				  sizeof(unsigned long long), 1, 0);
	CHECK(other_fd >= 0 && other_fd != outer_fd);
	CHECK(map_update(other_fd, &key, &other_value, BPF_ANY) == 0);
	unsigned long long ctx[16] = { 0 };
	union bpf_attr attr = { 0 };
	attr.test.prog_fd = prog_fd;
	attr.test.ctx_in = (unsigned long long)(unsigned long)ctx;
	attr.test.ctx_size_in = sizeof(ctx);
	CHECK(bpf_call(BPF_PROG_TEST_RUN, &attr) == 0);
	CHECK(attr.test.retval == 42);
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
	CHECK(fd >= 0);
	unsigned int keys[4] = { 1, 2, 3, 4 };
	unsigned long long values[4] = { 10, 20, 30, 40 };
	union bpf_attr attr = { 0 };
	attr.batch.map_fd = fd;
	attr.batch.keys = (unsigned long long)(unsigned long)keys;
	attr.batch.values = (unsigned long long)(unsigned long)values;
	attr.batch.count = 4;
	/* cilium/ebpf callers put BPF_NOEXIST here (BatchOptions.Flags); the
	 * kernel's update batch leaves batch.flags unchecked. */
	attr.batch.flags = BPF_NOEXIST;
	errno = 0;
	int ret = bpf_call(BPF_MAP_UPDATE_BATCH, &attr);
	CHECK(ret == 0);
	CHECK(attr.batch.count == 4);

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
		attr.batch.count = round == 0 ? 3 : 8 - drained;
		errno = 0;
		ret = bpf_call(BPF_MAP_LOOKUP_AND_DELETE_BATCH, &attr);
		CHECK(round == 0 ? ret == 0 : ret == -1 && errno == ENOENT);
		CHECK(attr.batch.count == (round == 0 ? 3 : 1));
		drained += attr.batch.count;
	}
	for (unsigned int i = 0; i < drained; i++)
		pairs_ok &= out_values[i] == out_keys[i] * 10ULL;
	CHECK(pairs_ok);
	unsigned long long left = 0;
	errno = 0;
	ret = map_lookup(fd, &keys[0], &left);
	CHECK(ret == -1 && errno == ENOENT);

	/* Null buffers with a non-zero count fail with EFAULT, not a crash. */
	memset(&attr, 0, sizeof(attr));
	attr.batch.map_fd = fd;
	attr.batch.count = 1;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_AND_DELETE_BATCH, &attr);
	CHECK(ret == -1 && errno == EFAULT);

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
	CHECK(ret == -1 && errno == ENOTSUP);
	CHECK(attr.batch.count == 0);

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
	CHECK(ret == 0 && attr.batch.count == 2);

	unsigned int partial[3] = { 3, 99, 4 };
	attr = (union bpf_attr){ .batch = { .map_fd = fd,
					    .keys = (unsigned long)partial,
					    .count = 3 } };
	errno = 0;
	ret = bpf_call(BPF_MAP_DELETE_BATCH, &attr);
	CHECK(ret == -1 && errno == ENOENT && attr.batch.count == 1);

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
	CHECK(ret == 0 && attr.batch.count == 2);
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
	CHECK(ret == 0 && attr.batch.count == 2);
	attr.batch.in_batch = (unsigned long)&lb_cursor;
	attr.batch.keys = (unsigned long)(lb_keys + 2);
	attr.batch.values = (unsigned long)(lb_vals + 2);
	attr.batch.count = 2;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_BATCH, &attr);
	CHECK(ret == -1 && errno == ENOENT && attr.batch.count == 1);
	unsigned int lookup_pairs = 0;
	for (unsigned int i = 0; i < 3; i++)
		lookup_pairs += lb_vals[i] == lb_keys[i] * 100ULL;
	CHECK(lookup_pairs == 3);
	/* A NULL out_batch fails with EFAULT after the page is copied. */
	attr.batch.in_batch = 0;
	attr.batch.out_batch = 0;
	attr.batch.count = 2;
	errno = 0;
	ret = bpf_call(BPF_MAP_LOOKUP_BATCH, &attr);
	CHECK(ret == -1 && errno == EFAULT);
	return 0;
}

static int check_map_flags_all(void)
{
	unsigned int key = 3, next_key = 0;
	unsigned long long value = 0x123456789abcdef0ULL, out = 0;

	const int types[] = { BPF_MAP_TYPE_HASH, BPF_MAP_TYPE_ARRAY, BPF_MAP_TYPE_QUEUE };
	for (unsigned i = 0; i < sizeof(types) / sizeof(*types); ++i) {
		int type = types[i];
		const void *k = type == BPF_MAP_TYPE_QUEUE ? NULL : &key;
		unsigned size = k ? sizeof(key) : 0;
		int ro = map_create(type, size, sizeof(value), 4, BPF_F_RDONLY);
		int wo = map_create(type, size, sizeof(value), 4, BPF_F_WRONLY);
		CHECK(ro >= 0 && wo >= 0);
		errno = 0;
		CHECK(map_update(ro, k, &value, BPF_ANY) == -1 && errno == EPERM);
		CHECK(map_update(wo, k, &value, BPF_ANY) == 0);
		errno = 0;
		CHECK(map_lookup(wo, k, &out) == -1 && errno == EPERM);
		if (type == BPF_MAP_TYPE_ARRAY) {
			CHECK(map_lookup(ro, k, &out) == 0);
			continue;
		}
		errno = 0;
		CHECK(map_lookup_and_delete(ro, k, &out) == -1 && errno == EPERM);
		errno = 0;
		CHECK(map_lookup_and_delete(wo, k, &out) == -1 && errno == EPERM);
		if (type == BPF_MAP_TYPE_HASH) {
			errno = 0;
			CHECK(map_delete(ro, k) == -1 && errno == EPERM);
			CHECK(map_lookup(ro, k, &out) == -1 && errno == ENOENT);
			CHECK(map_get_next_key(wo, NULL, &next_key) == -1 && errno == EPERM);
			CHECK(map_update(wo, k, &value, BPF_EXIST) == 0);
		}
	}

	/* Map-in-map RDONLY must reject before inner-fd lookup/dup */
	int mim_ro = map_create(BPF_MAP_TYPE_ARRAY_OF_MAPS, sizeof(unsigned int),
				sizeof(unsigned int), 2, BPF_F_RDONLY);
	CHECK(mim_ro >= 0);
	unsigned int outer_key = 0;
	int bogus_inner_fd = 99999;
	errno = 0;
	CHECK(map_update(mim_ro, &outer_key, &bogus_inner_fd, BPF_ANY) == -1 && errno == EPERM);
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
	CHECK(ioctl(event, PERF_EVENT_IOC_SET_BPF, prog) == 0);
	close(event);
	close(prog);
	return 0;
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
	CHECK(good_fd >= 0);
	int bad_fd = load_kprobe(bad, 4);
	CHECK(bad_fd < 0);
	CHECK(errno == EINVAL);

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
	CHECK(load_kprobe(lookup, 8) >= 0);
	return 0;
}

/* An outer map keeps its inner maps while any dup()ed outer fd is open. */
static int check_map_in_map_dup_close(void)
{
	alarm(5);
	int inner = map_create(BPF_MAP_TYPE_ARRAY, 4, 8, 2, 0);
	union bpf_attr attr = { 0 };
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
	CHECK(map_lookup(alias, &outer_key, &stored) == 0);
	CHECK(map_lookup(stored, &inner_key, &out) == 0);
	CHECK(out == 42);
	CHECK(close(alias) == 0);
	CHECK(map_lookup(stored, &inner_key, &out) == -1);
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
	CHECK(busy == 0);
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
	static const struct {
		const char *mode;
		int (*run)(void);
	} cases[] = {
		{ "gpu-maps", check_gpu_maps },
		{ "array-mmap", check_array_mmap },
		{ "first-updates", check_first_updates },
		{ "socket-owner", check_socket_owner },
		{ "perf-set-bpf", check_perf_set_bpf },
		{ "null-attr", check_null_attr },
		{ "lookup-errno", check_lookup_errno },
		{ "lookup-and-delete", check_lookup_and_delete },
		{ "queue-pop", check_queue_pop },
		{ "map-held-by-prog", check_map_held_by_prog },
		{ "inner-map-held-by-prog", check_inner_map_held_by_prog },
		{ "batch", check_batch },
		{ "map-flags-all", check_map_flags_all },
		{ "kprobe-verifier", check_kprobe_verifier },
		{ "map-in-map-dup-close", check_map_in_map_dup_close },
	};
	if (argc == 2)
		for (unsigned i = 0; i < sizeof(cases) / sizeof(*cases); ++i)
			if (!strcmp(argv[1], cases[i].mode))
				return cases[i].run();
	return 64;
}
