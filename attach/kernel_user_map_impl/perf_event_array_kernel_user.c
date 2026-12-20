/* SPDX-License-Identifier: MIT
 * Copyright (c) 2022, eunomia-bpf org
 */
#define _GNU_SOURCE
#include "kernel_user_map.h"
#include "perf_ring.h"
#include "bpftime_shm.h"
#include <linux/perf_event.h>
#include "libbpf/include/linux/filter.h"
#include <bpf/bpf.h>
#include <bpf/btf.h>
#include <bpf/libbpf.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>

_Static_assert(__atomic_always_lock_free(sizeof(int), 0) &&
		       __atomic_always_lock_free(sizeof(void *), 0),
	       "lock-free ring slots required");

static struct perf_ring_slot rings[PERF_RING_CAPACITY];

static void release_ring(void *ring)
{
	user_ring_buffer__free(ring);
}

long bpftime_kernel_user_perf_output(void *impl, const void *buf,
				     unsigned long size)
{
	struct kernel_user_map *map = impl;
	if (size > 0x1c0)
		return -E2BIG;
	if (map->ring_id <= 0)
		return -EPERM;
	struct perf_ring_slot *slot;
	int rc = find_ring_slot(rings, map->kernel_id, &slot);
	if (rc)
		return rc;
	struct user_ring_buffer *rb = get_ring(slot);
	if (!rb) {
		int fd = bpf_map_get_fd_by_id(map->ring_id);
		if (fd < 0)
			return errno ? -errno : -EPERM;
		rb = user_ring_buffer__new(fd, NULL);
		int err = rb ? 0 : (errno ? -errno : -ENOMEM);
		close(fd);
		if (!rb)
			return err;
		rb = publish_ring(slot, rb, release_ring);
	}
	// Wire format consumed by the transporter: u64 length, then payload.
	uint64_t *record =
		user_ring_buffer__reserve(rb, size + sizeof(*record));
	if (!record)
		return -errno;
	*record = size;
	memcpy(record + 1, buf, size);
	user_ring_buffer__submit(rb, record);
	return 0;
}

struct perf_daemon {
	struct kernel_map_slot event;
	int prog_fd;
	pid_t owner;
};
static struct perf_daemon daemons[DEFAULT_MAX_FD_COUNT];

static int create_transporter_prog(int user_ringbuf_fd,
				   int perf_event_array_fd);

void bpftime_init_perf_array(struct kernel_user_map *map)
{
	if (map->slot >= DEFAULT_MAX_FD_COUNT)
		return;
	struct perf_daemon *d = &daemons[map->slot];
	if (claim_slot(&d->event, map->kernel_id) != 1)
		return;

	char name[32];
	snprintf(name, sizeof(name), "ku_perf_id_%d", map->kernel_id);
	int ring = bpf_map_create(BPF_MAP_TYPE_USER_RINGBUF, name, 0, 0,
				  1024 * 1024, NULL);
	struct bpf_map_info info = { 0 };
	uint32_t len = sizeof(info);
	int perf = -1, event = -1, prog = -1;
	if (ring < 0 || bpf_obj_get_info_by_fd(ring, &info, &len) < 0)
		goto out;
	perf = bpf_map_get_fd_by_id(map->kernel_id);
	if (perf < 0)
		goto out;
	struct perf_event_attr attr = {
		.type = PERF_TYPE_SOFTWARE,
		.size = sizeof(attr),
		.config = PERF_COUNT_SW_CPU_CLOCK,
		.sample_period = 10000,
		.sample_type = PERF_SAMPLE_RAW,
	};
	event = syscall(SYS_perf_event_open, &attr, 0, -1, -1,
			PERF_FLAG_FD_CLOEXEC);
	if (event < 0)
		goto out;
	prog = create_transporter_prog(ring, perf);
	if (prog < 0 || ioctl(event, PERF_EVENT_IOC_SET_BPF, prog) < 0 ||
	    ioctl(event, PERF_EVENT_IOC_ENABLE, 0) < 0) {
		if (prog >= 0)
			close(prog);
		close(event);
		event = -1;
		goto out;
	}
	d->owner = getpid();
	d->prog_fd = prog;
	map->ring_id = info.id;
out:
	if (perf >= 0)
		close(perf);
	if (ring >= 0)
		close(ring);
	publish_slot(&d->event, event);
}

void bpftime_free_perf_array(struct kernel_user_map *map)
{
	if (map->slot >= DEFAULT_MAX_FD_COUNT)
		return;
	struct perf_daemon *d = &daemons[map->slot];
	if (take_slot(&d->event)) {
		if (d->owner == getpid())
			ioctl(d->event.fd, PERF_EVENT_IOC_DISABLE, 0);
		close(d->prog_fd);
		close_slot(&d->event);
	}
}

// Drain a length-prefixed user record into the stack buffer and emit it
// through the kernel perf array. The callback starts at instruction 86.
static int create_transporter_prog(int user_ringbuf_fd, int perf_event_array_fd)
{
#define ZERO(off) BPF_STX_MEM(BPF_DW, 10, 1, -off)
	const struct bpf_insn insns[] = {
		BPF_MOV64_REG(6, 1), BPF_MOV64_IMM(1, 0), ZERO(0x8), ZERO(0x10),
		ZERO(0x18), ZERO(0x20), ZERO(0x28), ZERO(0x30), ZERO(0x38),
		ZERO(0x40), ZERO(0x48), ZERO(0x50), ZERO(0x58), ZERO(0x60),
		ZERO(0x68), ZERO(0x70), ZERO(0x78), ZERO(0x80), ZERO(0x88),
		ZERO(0x90), ZERO(0x98), ZERO(0xa0), ZERO(0xa8), ZERO(0xb0),
		ZERO(0xb8), ZERO(0xc0), ZERO(0xc8), ZERO(0xd0), ZERO(0xd8),
		ZERO(0xe0), ZERO(0xe8), ZERO(0xf0), ZERO(0xf8), ZERO(0x100),
		ZERO(0x108), ZERO(0x110), ZERO(0x118), ZERO(0x120), ZERO(0x128),
		ZERO(0x130), ZERO(0x138), ZERO(0x140), ZERO(0x148), ZERO(0x150),
		ZERO(0x158), ZERO(0x160), ZERO(0x168), ZERO(0x170), ZERO(0x178),
		ZERO(0x180), ZERO(0x188), ZERO(0x190), ZERO(0x198), ZERO(0x1a0),
		ZERO(0x1a8), ZERO(0x1b0), ZERO(0x1b8), ZERO(0x1c0), ZERO(0x1c8),
		BPF_MOV64_REG(3, 10), BPF_ALU64_IMM(BPF_ADD, 3, -0x1c8),
		BPF_LD_IMM64_RAW_FULL(1, 1, 0, 0, user_ringbuf_fd, 0),
		BPF_LD_IMM64_RAW_FULL(2, 4, 0, 0, 22, 0), BPF_MOV64_IMM(4, 0),
		BPF_EMIT_CALL(BPF_FUNC_user_ringbuf_drain),
		BPF_ALU64_IMM(BPF_LSH, 0, 0x20),
		BPF_ALU64_IMM(BPF_ARSH, 0, 0x20), BPF_MOV64_IMM(1, 1),
		BPF_RAW_INSN(0x6d, 1, 0, 0xd, 0), BPF_MOV64_REG(4, 10),
		BPF_ALU64_IMM(BPF_ADD, 4, -0x1c0),
		BPF_LDX_MEM(BPF_DW, 5, 10, -0x1c8), BPF_MOV64_IMM(1, 0x1c1),
		BPF_RAW_INSN(0x2d, 1, 5, 2, 0), BPF_MOV64_IMM(5, 0x1c0),
		BPF_STX_MEM(BPF_DW, 10, 5, -0x1c8), BPF_MOV64_REG(1, 6),
		BPF_LD_IMM64_RAW_FULL(2, 1, 0, 0, perf_event_array_fd, 0),
		BPF_LD_IMM64_RAW_FULL(3, 0, 0, 0, (__s32)0xffffffff, 0),
		BPF_EMIT_CALL(BPF_FUNC_perf_event_output), BPF_MOV64_IMM(0, 0),
		BPF_EXIT_INSN(),
		// callback function
		BPF_MOV64_REG(7, 2), BPF_MOV64_REG(6, 1), BPF_MOV64_IMM(8, 0),
		BPF_MOV64_REG(1, 7), BPF_MOV64_IMM(2, 8), BPF_MOV64_REG(3, 6),
		BPF_MOV64_IMM(4, 0), BPF_MOV64_IMM(5, 0),
		BPF_EMIT_CALL(BPF_FUNC_dynptr_read),
		BPF_RAW_INSN(0x6d, 8, 0, 8, 0), BPF_LDX_MEM(BPF_DW, 2, 7, 0),
		BPF_RAW_INSN(0x25, 2, 0, 6, 0x01c0),
		BPF_ALU64_IMM(BPF_ADD, 7, 8), BPF_MOV64_REG(1, 7),
		BPF_MOV64_REG(3, 6), BPF_MOV64_IMM(4, 8), BPF_MOV64_IMM(5, 0),
		BPF_EMIT_CALL(BPF_FUNC_dynptr_read), BPF_MOV64_IMM(0, 1),
		BPF_EXIT_INSN()
	};
#undef ZERO

	struct btf *btf = btf__new_empty();
	if (!btf)
		return -1;
	int bpf_dynptr_st = btf__add_struct(btf, "bpf_dynptr", 0);
	int bpf_dynptr_ptr = btf__add_ptr(btf, bpf_dynptr_st);
	int void_ptr = btf__add_ptr(btf, 0);
	int long_ty = btf__add_int(btf, "long", 8, 1);
	int int_ty = btf__add_int(btf, "int", 4, 1);

	int cb_func_proto = btf__add_func_proto(btf, long_ty);
	btf__add_func_param(btf, "dynptr", bpf_dynptr_ptr);
	btf__add_func_param(btf, "context", void_ptr);
	int cb_func = btf__add_func(btf, "transporter_cb", BTF_FUNC_STATIC,
				    cb_func_proto);
	int main_func_proto = btf__add_func_proto(btf, int_ty);
	btf__add_func_param(btf, "ctx", void_ptr);
	int main_func = btf__add_func(btf, "transporter", BTF_FUNC_GLOBAL,
				      main_func_proto);

	uint32_t size;
	const void *data = btf__raw_data(btf, &size);
	int btf_fd = data ? bpf_btf_load(data, size, NULL) : -1;
	btf__free(btf);
	if (btf_fd < 0)
		return -1;
	int fds[] = { user_ringbuf_fd, perf_event_array_fd };
	struct bpf_func_info funcs[] = {
		{ .insn_off = 0, .type_id = main_func },
		{ .insn_off = 86, .type_id = cb_func },
	};
	LIBBPF_OPTS(bpf_prog_load_opts, opts, .fd_array = fds,
		    .prog_btf_fd = btf_fd, .func_info = funcs,
		    .func_info_cnt = sizeof(funcs) / sizeof(*funcs),
		    .func_info_rec_size = sizeof(*funcs));
	int fd = bpf_prog_load(BPF_PROG_TYPE_PERF_EVENT, "transporter", "GPL",
			       insns, sizeof(insns) / sizeof(*insns), &opts);
	close(btf_fd);
	return fd;
}
