// SPDX-License-Identifier: MIT
#include <ebpf-vm.h>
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

static struct ebpf_vm *load(const char *path, const char *name)
{
	struct bpf_object *obj = bpf_object__open_file(path, NULL);
	if (!obj)
		return NULL;
	struct bpf_program *prog = bpf_object__find_program_by_name(obj, name);
	struct ebpf_vm *vm = prog ? ebpf_create("ubpf") : NULL;
	if (vm && ebpf_load(vm, bpf_program__insns(prog),
			    bpf_program__insn_cnt(prog) * sizeof(struct bpf_insn),
			    NULL)) {
		ebpf_destroy(vm);
		vm = NULL;
	}
	bpf_object__close(obj);
	return vm;
}

__attribute__((noinline)) static uint64_t probe(const char *a, int b, uint64_t c)
{
	return a[b] + c;
}

static bool measure(struct ebpf_vm *begin, struct ebpf_vm *end)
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
		if (ebpf_exec(begin, &regs, sizeof(regs), &result))
			return false;
		regs.RC = probe("hello", i % 4, i);
		if (ebpf_exec(end, &regs, sizeof(regs), &result))
			return false;
	}
	clock_gettime(CLOCK_MONOTONIC, &stop);
	double ns = (stop.tv_sec - start.tv_sec) * 1e9 + stop.tv_nsec - start.tv_nsec;
	printf("avg function elapse time: %lf ns\n", ns / iter);
	return true;
}

int main(int argc, char **argv)
{
	if (argc != 3)
		return 1;
	struct ebpf_vm *begin = load(argv[1], "__bench_uprobe");
	struct ebpf_vm *end = load(argv[2], "__bench_uretprobe");
	bool ok = begin && end && measure(begin, end);
	ebpf_destroy(end);
	ebpf_destroy(begin);
	return ok ? 0 : 1;
}
