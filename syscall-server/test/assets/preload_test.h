// SPDX-License-Identifier: MIT
#pragma once
#include <linux/perf_event.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))

struct test_case {
	const char *name;
	int (*run)(void);
};

static int run_case(int argc, char **argv, const struct test_case *cases,
		    size_t count)
{
	if (argc != 2)
		return 64;
	for (size_t i = 0; i < count; ++i)
		if (!strcmp(argv[1], cases[i].name))
			return cases[i].run();
	return 64;
}

static int open_software_event(struct perf_event_attr attr)
{
	attr.type = PERF_TYPE_SOFTWARE;
	attr.size = sizeof(attr);
	return syscall(__NR_perf_event_open, &attr, -1, 0, -1, 0);
}
