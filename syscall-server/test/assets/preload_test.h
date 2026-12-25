// SPDX-License-Identifier: MIT
#pragma once
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/perf_event.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

/* Keep each helper's failure codes visible to the parent. */
#define REQUIRE(expr, code, ...) do { \
	if (!(expr)) { \
		__VA_ARGS__; \
		return (code); \
	} \
} while (0)
#define REQUIRE_IO(expr, op, code) REQUIRE(expr, code, perror(op))

#define FAILED_WITH(call, expected) ((call) == -1 && errno == (expected))

// Pipe setup and fork have distinct failure codes in each caller.
static inline int fork_with_gate(int gate[2], pid_t *child)
{
	REQUIRE(!pipe(gate), -1);
	*child = fork();
	return 0;
}

// The preload test calls libc. The seccomp test issues the instruction directly.
#ifndef TEST_SYSCALL
#define TEST_SYSCALL syscall
#endif

static inline int bpf_call(int cmd, union bpf_attr *attr)
{
	if (cmd == BPF_PROG_LOAD)
		errno = 0;
	return TEST_SYSCALL(__NR_bpf, cmd, (long)attr, sizeof(*attr), 0, 0, 0);
}

#define LOAD(type, code, ...) \
	bpf_call(BPF_PROG_LOAD, &(union bpf_attr){ \
		.prog_type = BPF_PROG_TYPE_##type, .insns = (uintptr_t)(code), \
		.insn_cnt = ARRAY_SIZE(code), .license = (uintptr_t)"GPL", __VA_ARGS__ })

// Only evaluate the selected case, including its fixture arguments.
#define RUN_CASE(name, call) do { if (!strcmp(argv[1], name)) return (call); } while (0)

#define software_event(...) \
	TEST_SYSCALL(__NR_perf_event_open, (long)&(struct perf_event_attr){ \
		.type = PERF_TYPE_SOFTWARE, .size = sizeof(struct perf_event_attr), \
		__VA_ARGS__ }, -1, 0, -1, 0, 0)
