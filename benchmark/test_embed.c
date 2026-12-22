// SPDX-License-Identifier: MIT
#include "bpftime_shm.h"
#include "event.h"
#include <asm/ptrace.h>
#include <bpf/libbpf.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if defined(__x86_64__)
typedef struct pt_regs registers;
#define ARG1 rdi
#define ARG2 rsi
#define ARG3 rdx
#define RC rax
#elif defined(__aarch64__)
typedef struct user_pt_regs registers;
#define ARG1 regs[0]
#define ARG2 regs[1]
#define ARG3 regs[2]
#define RC regs[0]
#elif defined(__riscv)
typedef struct user_regs_struct registers;
#define ARG1 a0
#define ARG2 a1
#define ARG3 a2
#define RC a0
#endif

static bool load(bpftime_attach_ctx *ctx, struct bench_event *src,
		 const char *path, int type, const char *name)
{
	struct bpf_object *obj = bpf_object__open_file(path, NULL);
	if (!obj)
		return false;
	struct bpf_program *prog = bpf_object__find_program_by_name(obj, name);
	bool ok = prog && bench_load(ctx, src, type, name,
			(const struct ebpf_inst *)bpf_program__insns(prog),
			bpf_program__insn_cnt(prog), NULL);
	bpf_object__close(obj);
	return ok;
}

__attribute__((noinline)) static uint64_t probe(const char *a, int b, uint64_t c)
{
	return a[b] + c;
}

static bool measure(struct bench_event *begin, struct bench_event *end)
{
	const int iter = 100000;
	struct timespec start, stop;
	registers regs = {};
	uint64_t result;
	clock_gettime(CLOCK_MONOTONIC, &start);
	for (int i = 0; i < iter; ++i) {
		regs.ARG1 = (uintptr_t)"hello";
		regs.ARG2 = i % 4;
		regs.ARG3 = i;
		if (begin->run(begin->data, &regs, sizeof(regs), &result))
			return false;
		regs.RC = probe("hello", i % 4, i);
		if (end->run(end->data, &regs, sizeof(regs), &result))
			return false;
	}
	clock_gettime(CLOCK_MONOTONIC, &stop);
	double ns = (stop.tv_sec - start.tv_sec) * 1e9 + stop.tv_nsec - start.tv_nsec;
	printf("avg function elapse time: %lf ns\n", ns / iter);
	return true;
}

int main(int argc, char **argv)
{
	char name[64];
	snprintf(name, sizeof(name), "bpftime-embed-%d", getpid());
	if (argc != 3 || setenv("BPFTIME_GLOBAL_SHM_NAME", name, 1))
		return 1;
	bpftime_initialize_global_shm(SHM_CREATE_ONLY);
	if (!bpftime_global_shm_is_initialized())
		return 1;
	bpftime_config()->jit_enabled = false;
	struct bench_event begin = { NULL, NULL, -1, -1, -1 }, end = begin;
	bpftime_attach_ctx *ctx = bpftime_attach_ctx_create();
	int failed = 0;
	bool ok = ctx && load(ctx, &begin, argv[1], 2001, "__bench_uprobe") &&
		  load(ctx, &end, argv[2], 2002, "__bench_uretprobe") &&
		  !bpftime_attach_ctx_init_from_handlers(ctx, &failed) &&
		  !failed && begin.run && end.run && measure(&begin, &end);
	bpftime_ctx_destroy(ctx);
	bench_close(&end);
	bench_close(&begin);
	bpftime_destroy_global_shm();
	bpftime_remove_global_shm();
	return ok ? 0 : 1;
}
