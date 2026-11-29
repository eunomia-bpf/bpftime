// SPDX-License-Identifier: MIT
#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/bpf.h>
#include <linux/bpf_perf_event.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <sched.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

struct sample {
	uint64_t count, id, time, ip, sp, period, read_error, stack_bytes, word,
		pcs[4], cpus, mappings, mapping_pid, local_call;
};
static int bpf(int command, union bpf_attr *attr)
{
	return syscall(SYS_bpf, command, attr, sizeof(*attr));
}
static uint64_t now(void)
{
	struct timespec t;
	clock_gettime(CLOCK_MONOTONIC, &t);
	return (uint64_t)t.tv_sec * 1000000000 + t.tv_nsec;
}
static void path(char *out, const char *dir, const char *file)
{
	snprintf(out, 512, "%s/%s", dir, file);
}
static void touch(const char *dir, const char *file)
{
	char name[512];
	path(name, dir, file);
	int fd = open(name, O_WRONLY | O_CREAT | O_CLOEXEC, 0600);
	if (fd >= 0)
		close(fd);
}
static int exists(const char *dir, const char *file)
{
	char name[512];
	path(name, dir, file);
	return !access(name, F_OK);
}
#define I(c, d, s, o, i)                                                       \
	{ .code = (c), .dst_reg = (d), .src_reg = (s), .off = (o), .imm = (i) }
static void ring_read(const struct perf_event_mmap_page *page,
		      uint64_t position, void *out, size_t bytes)
{
	const char *data = (const char *)page + page->data_offset;
	size_t offset = position % page->data_size;
	size_t first = bytes < page->data_size - offset ?
			       bytes :
			       page->data_size - offset;
	memcpy(out, data + offset, first);
	memcpy((char *)out + first, data, bytes - first);
}
// Go collectors enter the kernel directly, through the seccomp layer.
static int raw_epoll_create(void)
{
	long result;
	__asm__ volatile("syscall"
			 : "=a"(result)
			 : "0"((long)SYS_epoll_create1),
			   "D"((long)EPOLL_CLOEXEC)
			 : "rcx", "r11", "memory");
	if (result < 0) {
		errno = (int)-result;
		return -1;
	}
	return (int)result;
}
static int loader(const char *dir, int frequency)
{
	const int mapping_only = frequency == 2;
	union bpf_attr attr = { 0 };
	attr.map_type = BPF_MAP_TYPE_ARRAY;
	attr.key_size = 4;
	attr.value_size = sizeof(struct sample);
	attr.max_entries = 1;
	int map = bpf(BPF_MAP_CREATE, &attr);
	if (map < 0) {
		perror("map create");
		return 2;
	}
	struct stat pid_namespace;
	if (stat("/proc/self/ns/pid", &pid_namespace))
		return 2;
	struct bpf_insn code[] = {
		I(0xbf, 7, 1, 0, 0), I(0x18, 1, BPF_PSEUDO_MAP_FD, 0, map),
		I(0, 0, 0, 0, 0), I(0x62, 10, 0, -4, 0), I(0xbf, 2, 10, 0, 0),
		I(0x07, 2, 0, 0, -4), I(0x85, 0, 0, 0, 1), I(0x15, 0, 0, 0, 0),
		I(0xbf, 6, 0, 0, 0), I(0x79, 0, 6, 0, 0), I(0x07, 0, 0, 0, 1),
		I(0x7b, 6, 0, 0, 0), I(0x85, 0, 0, 0, 14), I(0x7b, 6, 0, 8, 0),
		I(0x18, 1, 0, 0, (uint32_t)pid_namespace.st_dev),
		I(0, 0, 0, 0, (uint64_t)pid_namespace.st_dev >> 32),
		I(0x18, 2, 0, 0, (uint32_t)pid_namespace.st_ino),
		I(0, 0, 0, 0, (uint64_t)pid_namespace.st_ino >> 32),
		I(0xbf, 3, 10, 0, 0), I(0x07, 3, 0, 0, -16),
		I(0xb7, 4, 0, 0, 8), I(0x85, 0, 0, 0, 120),
		I(0x61, 0, 10, -12, 0), I(0x67, 0, 0, 0, 32),
		I(0x61, 1, 10, -16, 0), I(0x4f, 0, 1, 0, 0),
		I(0x79, 2, 6, 8, 0), I(0x1d, 0, 2, 1, 0), I(0xb7, 0, 0, 0, 0),
		I(0x7b, 6, 0, 8, 0), I(0x85, 0, 0, 0, 5), I(0x7b, 6, 0, 16, 0),
		I(0x79, 0, 7, offsetof(struct bpf_perf_event_data, regs.rip),
		  0),
		I(0x7b, 6, 0, 24, 0),
		I(0x79, 3, 7, offsetof(struct bpf_perf_event_data, regs.rsp),
		  0),
		I(0x7b, 6, 3, 32, 0),
		I(0x79, 0, 7,
		  offsetof(struct bpf_perf_event_data, sample_period), 0),
		I(0x7b, 6, 0, 40, 0), I(0xbf, 1, 6, 0, 0), I(0x07, 1, 0, 0, 64),
		I(0xb7, 2, 0, 0, 8), I(0x85, 0, 0, 0, 112),
		I(0x7b, 6, 0, 48, 0),
		// A zero-sized read succeeds for every source address.
		I(0xbf, 1, 6, 0, 0), I(0x07, 1, 0, 0, 64), I(0xb7, 2, 0, 0, 0),
		I(0xb7, 3, 0, 0, 1), I(0x85, 0, 0, 0, 112), I(0x15, 0, 0, 1, 0),
		I(0x7b, 6, 0, 48, 0), I(0xbf, 1, 7, 0, 0), I(0xbf, 2, 6, 0, 0),
		I(0x07, 2, 0, 0, 72), I(0xb7, 3, 0, 0, 32),
		I(0xb7, 4, 0, 0, BPF_F_USER_STACK), I(0x85, 0, 0, 0, 67),
		I(0x7b, 6, 0, 56, 0), I(0x85, 0, 0, 0, 8), I(0xb7, 1, 0, 0, 1),
		I(0x6f, 1, 0, 0, 0), I(0x79, 0, 6, 104, 0), I(0x4f, 0, 1, 0, 0),
		I(0x7b, 6, 0, 104, 0),
		// Relative offset 3 also names a registered helper ID.
		I(0x85, 0, BPF_PSEUDO_CALL, 0, 3),
		I(0x7b, 6, 0, offsetof(struct sample, local_call), 0),
		I(0xb7, 0, 0, 0, 0), I(0x95, 0, 0, 0, 0),
		I(0xb7, 0, 0, 0, 0x5a5a), I(0x95, 0, 0, 0, 0)
	};
	code[7].off = (sizeof(code) / sizeof(code[0])) - 4 - 8;
	memset(&attr, 0, sizeof(attr));
	char license[] = "GPL";
	char log[4096] = { 0 };
	attr.prog_type = BPF_PROG_TYPE_PERF_EVENT;
	attr.insn_cnt = sizeof(code) / sizeof(code[0]);
	attr.insns = (uintptr_t)code;
	attr.license = (uintptr_t)license;
	attr.log_buf = (uintptr_t)log;
	attr.log_size = sizeof(log);
	attr.log_level = 1;
	int prog = mapping_only ? -1 : bpf(BPF_PROG_LOAD, &attr);
	if (!mapping_only && prog < 0) {
		perror("program load");
		fputs(log, stderr);
		return 3;
	}
	struct perf_event_attr pe = { 0 };
	pe.size = sizeof(pe);
	pe.type = PERF_TYPE_SOFTWARE;
	pe.config = PERF_COUNT_SW_CPU_CLOCK;
	pe.disabled = 1;
	pe.exclude_kernel = 1;
	pe.exclude_hv = 1;
	pe.freq = frequency;
	pe.sample_period = frequency ? 99 : 10000000;
	int events[2 * CPU_SETSIZE], event_count = 0;
	struct perf_event_mmap_page *rings[CPU_SETSIZE];
	int ring_count = 0, epoll_fd = raw_epoll_create();
	const size_t ring_bytes = (size_t)getpagesize() * 9;
	uint64_t mappings = 0, mapping_pid = 0;
	if (epoll_fd < 0)
		return 12;
	cpu_set_t allowed;
	sched_getaffinity(0, sizeof(allowed), &allowed);
	for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
		if (CPU_ISSET(cpu, &allowed)) {
			if (!mapping_only) {
				int event =
					syscall(SYS_perf_event_open, &pe, -1,
						cpu, -1, PERF_FLAG_FD_CLOEXEC);
				int linked =
					event < 0 ?
						-1 :
						ioctl(event,
						      PERF_EVENT_IOC_SET_BPF,
						      prog);
				printf("clock_cpu=%d set_bpf_return=%d\n", cpu,
				       linked);
				fflush(stdout);
				if (event < 0 || linked < 0 ||
				    ioctl(event, PERF_EVENT_IOC_ENABLE, 0)) {
					perror("clock link");
					return 4;
				}
				events[event_count++] = event;
			}
			struct perf_event_attr mapping = { 0 };
			mapping.size = sizeof(mapping);
			mapping.type = PERF_TYPE_SOFTWARE;
			mapping.config = PERF_COUNT_SW_DUMMY;
			mapping.disabled = mapping.mmap = mapping.mmap2 =
				mapping.watermark = 1;
			mapping.wakeup_watermark = 1;
			mapping.sample_id_all = frequency == 0;
			mapping.sample_type = frequency == 0 ?
						      PERF_SAMPLE_TID |
							      PERF_SAMPLE_TIME |
							      PERF_SAMPLE_CPU :
						      0;
			int fd = syscall(SYS_perf_event_open, &mapping, -1, cpu,
					 -1, PERF_FLAG_FD_CLOEXEC);
			if (fd < 0)
				return 12;
			rings[ring_count] =
				mmap(0, ring_bytes, PROT_READ | PROT_WRITE,
				     MAP_SHARED, fd, 0);
			struct epoll_event ready = { .events = EPOLLIN,
						     .data.u32 = ring_count };
			if (rings[ring_count] == MAP_FAILED ||
			    epoll_ctl(epoll_fd, EPOLL_CTL_ADD, fd, &ready) ||
			    ioctl(fd, PERF_EVENT_IOC_ENABLE, 0))
				return 12;
			++ring_count;
			events[event_count++] = fd;
		}
	touch(dir, "ready");
	uint64_t end = now() + 15000000000ULL;
	int disabled = 0, closed = 0;
	while (!exists(dir, "done") && now() < end) {
		if (!disabled && exists(dir, "disable")) {
			for (int i = 0; i < event_count; i++)
				if (ioctl(events[i], PERF_EVENT_IOC_DISABLE, 0))
					return 5;
			disabled = 1;
			touch(dir, "disabled");
		}
		if (disabled && !closed && exists(dir, "enable")) {
			for (int i = 0; i < event_count; i++)
				if (ioctl(events[i], PERF_EVENT_IOC_ENABLE, 0))
					return 6;
			disabled = 0;
			touch(dir, "enabled");
		}
		if (!closed && exists(dir, "close")) {
			for (int i = 0; i < ring_count; ++i)
				munmap(rings[i], ring_bytes);
			ring_count = 0;
			for (int i = 0; i < event_count; i++)
				close(events[i]);
			closed = 1;
			touch(dir, "closed");
		}
		struct epoll_event ready[CPU_SETSIZE];
		int count = epoll_wait(epoll_fd, ready, CPU_SETSIZE, 0);
		if (count < 0)
			return 12;
		for (int i = 0; i < count; ++i) {
			if (ready[i].data.u32 >= (unsigned)ring_count)
				continue;
			struct perf_event_mmap_page *page =
				rings[ready[i].data.u32];
			uint64_t head = __atomic_load_n(&page->data_head,
							__ATOMIC_ACQUIRE);
			uint64_t tail = page->data_tail;
			while (tail < head) {
				struct perf_event_header header;
				ring_read(page, tail, &header, sizeof(header));
				if (header.size < sizeof(header) ||
				    header.size > head - tail)
					return 12;
				if (header.type == PERF_RECORD_MMAP2) {
					char name[256] = { 0 };
					if (header.size < 80)
						return 12;
					size_t length = header.size - 72;
					ring_read(page, tail + 72, name,
						  length < sizeof(name) ?
							  length :
							  sizeof(name) - 1);
					if (strstr(name,
						   "bpftime-software-perf-test-helper")) {
						uint32_t ids[2];
						ring_read(page, tail + 8, ids,
							  sizeof(ids));
						if (frequency == 0) {
							uint64_t trailer[3];
							ring_read(
								page,
								tail + header.size -
									sizeof(trailer),
								trailer,
								sizeof(trailer));
							if (trailer[0] !=
								    ((uint64_t)ids[1]
									     << 32 |
								     ids[0]) ||
							    !trailer[1])
								return 12;
						} else if (header.size !=
							   ((72 + strlen(name) +
							     1 + 7) &
							    ~7)) {
							return 12;
						}
						++mappings;
						mapping_pid = ids[0];
					}
				}
				tail += header.size;
			}
			__atomic_store_n(&page->data_tail, tail,
					 __ATOMIC_RELEASE);
		}
		struct sample value;
		uint32_t key = 0;
		memset(&attr, 0, sizeof(attr));
		attr.map_fd = map;
		attr.key = (uintptr_t)&key;
		attr.value = (uintptr_t)&value;
		if (bpf(BPF_MAP_LOOKUP_ELEM, &attr))
			return 7;
		value.mappings = mappings;
		value.mapping_pid = mapping_pid;
		char name[512], pending[512];
		path(name, dir, "sample");
		path(pending, dir, "sample.next");
		FILE *out = fopen(pending, "wb");
		if (!out)
			return 8;
		fwrite(&value, sizeof(value), 1, out);
		fclose(out);
		if (rename(pending, name))
			return 8;
		usleep(10000);
	}
	if (now() >= end)
		return 9;
	return 0;
}
static void *work(void *unused)
{
	(void)unused;
	printf("pid=%d tid=%ld\n", getpid(), syscall(SYS_gettid));
	fflush(stdout);
	cpu_set_t allowed;
	sched_getaffinity(0, sizeof(allowed), &allowed);
	int cpus[2], n = 0;
	for (int c = 0; c < CPU_SETSIZE && n < 2; c++)
		if (CPU_ISSET(c, &allowed))
			cpus[n++] = c;
	uint64_t start = now(), end = start + 1800000000ULL;
	volatile uint64_t x = 1;
	while (now() < end) {
		cpu_set_t chosen;
		CPU_ZERO(&chosen);
		CPU_SET(cpus[((now() - start) / 100000000) % n], &chosen);
		sched_setaffinity(0, sizeof(chosen), &chosen);
		uint64_t until = now() + 20000000;
		while (now() < until)
			for (int i = 0; i < 4096; i++)
				x = x * 1664525 + 1013904223;
	}
	return 0;
}
static uint64_t bench_iterations;
static void *benchmark_worker(void *unused)
{
	(void)unused;
	volatile uint64_t x = 1;
	for (uint64_t i = 0; i < bench_iterations; i++)
		x = x * 1664525 + 1013904223;
	return 0;
}
int main(int argc, char **argv)
{
	if (argc == 4 && !strcmp(argv[1], "loader"))
		return loader(argv[2], atoi(argv[3]));
	if (argc == 2 && !strcmp(argv[1], "workload")) {
		pthread_t thread;
		if (pthread_create(&thread, 0, work, 0) ||
		    pthread_join(thread, 0))
			return 10;
		return 7;
	}
	if (argc == 4 && !strcmp(argv[1], "bench")) {
		int count = atoi(argv[2]);
		if (count < 1 || count > 4)
			return 11;
		bench_iterations = strtoull(argv[3], 0, 10);
		pthread_t threads[4];
		uint64_t begin = now();
		for (int i = 0; i < count; i++)
			if (pthread_create(&threads[i], 0, benchmark_worker, 0))
				return 12;
		for (int i = 0; i < count; i++)
			pthread_join(threads[i], 0);
		printf("bench_ns=%llu\n", (unsigned long long)(now() - begin));
		return 0;
	}
	return 1;
}
