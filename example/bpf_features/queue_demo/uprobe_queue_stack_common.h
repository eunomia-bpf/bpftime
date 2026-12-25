// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Shared userspace helpers for BPF queue (FIFO) and stack (LIFO) demos */
#ifndef BPFTIME_EXAMPLE_QUEUE_STACK_COMMON_H
#define BPFTIME_EXAMPLE_QUEUE_STACK_COMMON_H

#include <sys/syscall.h>
#include <linux/bpf.h>
#include "../../common/bpftime_example.h"

#define warn(...) fprintf(stderr, __VA_ARGS__)

struct event_data {
	uint64_t timestamp;
	uint32_t pid;
	uint32_t tid;
	uint32_t counter;
	uint32_t function_id;
	int32_t input_value;
	char comm[16];
};

static inline long map_pop_elem_syscall(int fd, void *value)
{
	union bpf_attr attr = {};
	attr.map_fd = fd;
	attr.value = (uint64_t)(unsigned long)value;

	return syscall(__NR_bpf, BPF_MAP_LOOKUP_AND_DELETE_ELEM, &attr,
		       sizeof(attr));
}

static inline long map_peek_elem_syscall(int fd, void *value)
{
	union bpf_attr attr = {};
	attr.map_fd = fd;
	attr.value = (uint64_t)(unsigned long)value;

	return syscall(__NR_bpf, BPF_MAP_LOOKUP_ELEM, &attr, sizeof(attr));
}

static inline int process_container_events(int map_fd, bool is_stack)
{
	struct event_data event;
	int events_processed = 0;

	if (is_stack)
		printf("=== Starting to pop events from stack (LIFO order) ===\n");

	while (1) {
		int ret = map_pop_elem_syscall(map_fd, &event);
		if (ret != 0) {
			if (ret == -ENOENT || errno == ENOENT) {
				break;
			} else {
				if (is_stack)
					warn("Failed to pop from stack: %d (errno: %d)\n",
					     ret, errno);
				else
					warn("Failed to pop element from queue: %d (errno: %d)\n",
					     ret, errno);
				return -1;
			}
		}

		events_processed++;

		time_t timestamp_sec = event.timestamp / 1000000000ULL;
		uint64_t timestamp_nsec = event.timestamp % 1000000000ULL;
		struct tm *tm_info = localtime(&timestamp_sec);
		char time_str[64];
		strftime(time_str, sizeof(time_str), "%H:%M:%S", tm_info);

		if (is_stack)
			printf("[%s.%03lu] [stack pop #%d] ", time_str,
			       timestamp_nsec / 1000000, events_processed);
		else
			printf("[%s.%03lu] ", time_str,
			       timestamp_nsec / 1000000);

		const char *called = is_stack ? "" : " called";
		if (event.function_id == 1) {
			printf("target_function()%s - PID:%u TID:%u input:%d counter:%u process:%s\n",
			       called, event.pid, event.tid, event.input_value,
			       event.counter, event.comm);
		} else if (event.function_id == 2) {
			printf("secondary_function()%s - PID:%u TID:%u counter:%u process:%s\n",
			       called, event.pid, event.tid, event.counter,
			       event.comm);
		} else {
			printf("unknown function (ID:%u)%s - PID:%u TID:%u counter:%u process:%s\n",
			       event.function_id, called, event.pid, event.tid,
			       event.counter, event.comm);
		}
	}

	if (is_stack && events_processed > 0)
		printf("=== Stack pop completed, processed %d events ===\n",
		       events_processed);

	return events_processed;
}

static inline void show_container_stats(int map_fd, bool is_stack)
{
	struct event_data temp_event;
	const char *label = is_stack ? "Stack" : "Queue";
	const char *pos = is_stack ? "top" : "head";

	int peek_ret = map_peek_elem_syscall(map_fd, &temp_event);
	if (peek_ret == 0) {
		printf("%s status: non-empty (%s event: function_id=%u, counter=%u)\n",
		       label, pos, temp_event.function_id, temp_event.counter);
	} else if (peek_ret == -ENOENT || errno == ENOENT) {
		printf("%s status: empty\n", label);
	} else {
		printf("%s status: query failed (error: %d, errno: %d)\n",
		       label, peek_ret, errno);
	}
}

#define BPFTIME_QUEUE_STACK_MAIN(prefix, map_field, is_stack, cap_name,        \
				 low_name, extra_banner)                       \
	int main(int argc, char **argv)                                        \
	{                                                                      \
		struct prefix *skel;                                           \
		int err;                                                       \
		int map_fd;                                                    \
		(void)argc;                                                    \
		(void)argv;                                                    \
		bpftime_example_verbose = true;                                \
		libbpf_set_print(bpftime_example_libbpf_print_fn);             \
		skel = prefix##__open();                                       \
		if (!skel) {                                                   \
			warn("Failed to open BPF skeleton\n");                 \
			return 1;                                              \
		}                                                              \
		err = prefix##__load(skel);                                    \
		if (err) {                                                     \
			warn("Failed to load BPF skeleton: %d\n", err);        \
			goto cleanup;                                          \
		}                                                              \
		err = prefix##__attach(skel);                                  \
		if (err) {                                                     \
			warn("Failed to attach BPF program: %d\n", err);       \
			goto cleanup;                                          \
		}                                                              \
		map_fd = bpf_map__fd(skel->maps.map_field);                    \
		if (map_fd < 0) {                                              \
			warn("Failed to get " low_name " map fd\n");           \
			err = -1;                                              \
			goto cleanup;                                          \
		}                                                              \
		printf(cap_name " Map FD: %d\n", map_fd);                      \
		printf("eBPF program successfully attached to uprobe\n");      \
		printf("Starting " low_name " event monitoring...\n");         \
		if ((extra_banner)[0] != '\0')                                 \
			printf("%s\n", (extra_banner));                        \
		printf("Press Ctrl+C to stop\n\n");                            \
		if (signal(SIGINT, bpftime_example_sig_handler) == SIG_ERR) {  \
			warn("Cannot set signal handler\n");                   \
			err = 1;                                               \
			goto cleanup;                                          \
		}                                                              \
		while (!bpftime_example_exiting) {                             \
			show_container_stats(map_fd, (is_stack));              \
			int events_count =                                     \
				process_container_events(map_fd, (is_stack));  \
			if (events_count < 0) {                                \
				warn("Error processing " low_name " events\n");\
				break;                                         \
			}                                                      \
			if (events_count > 0)                                  \
				printf("Processed %d events this round\n\n",   \
				       events_count);                          \
			sleep(1);                                              \
		}                                                              \
	cleanup:                                                               \
		prefix##__destroy(skel);                                       \
		printf("\nProgram exiting\n");                                 \
		return -err;                                                   \
	}

#endif /* BPFTIME_EXAMPLE_QUEUE_STACK_COMMON_H */
