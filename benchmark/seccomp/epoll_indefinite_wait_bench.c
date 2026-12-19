/* SPDX-License-Identifier: MIT
 * Rootless seccomp A/B bench (Linux x86-64), one measurement per process:
 *   cpu [seconds]  process CPU of a sliced epoll_pwait(-1) over a quiet window
 *   lat [gap-ms]   eventfd write-to-return wakeup latency, 200 samples
 * Run with BPFTIME_GO_SECCOMP=1 and the syscall server preloaded; raw
 * syscalls keep the seccomp notification path as the one being measured. */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <string.h>
#define LAT 200
static int epfd, wakefd, latency_mode;
static volatile int keep_waking = 1;
static int64_t samples[LAT];

static long raw(long nr, long a1, long a2, long a3, long a4, long a5, long a6)
{
	long ret;
	register long r10 __asm__("r10") = a4, r8 __asm__("r8") = a5,
		      r9 __asm__("r9") = a6;
	__asm__ volatile("syscall":"=a"(ret):"a"(nr),"D"(a1),"S"(a2),"d"(a3),
			 "r"(r10),"r"(r8),"r"(r9):"rcx","r11","memory");
	return (unsigned long)ret > -4096UL ? (errno = (int)-ret, -1) : ret;
}

static int64_t now_ns(clockid_t clock)
{
	struct timespec ts;
	return clock_gettime(clock, &ts) ? 0 :
		ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int cmp64(const void *a, const void *b)
{
	int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
	return (x > y) - (x < y);
}

static int setup_epoll(void)
{
	epfd = (int)raw(__NR_epoll_create1, 0, 0, 0, 0, 0, 0);
	wakefd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
	struct epoll_event ev = { .events = EPOLLIN, .data.fd = wakefd };
	return epfd < 0 || wakefd < 0 ||
		       epoll_ctl(epfd, EPOLL_CTL_ADD, wakefd, &ev)
		       ? -1
		       : 0;
}

/* One sliced wait, draining the eventfd each time it returns. */
static int wait_epoll(void)
{
	struct epoll_event events[4];
	eventfd_t value;
	if (raw(__NR_epoll_pwait, epfd, (long)events, 4, -1, 0, 0) < 0 &&
	    errno != EINTR)
		return -1;
	while (eventfd_read(wakefd, &value) == 0)
		;
	return 0;
}

/* lat mode: LAT fixed-gap timestamped writes. cpu mode: slow periodic writes
 * until keep_waking clears, keeping the sliced wait cycling. */
static void *waker(void *arg)
{
	const long gap = (long)(intptr_t)arg;
	const uint64_t one = 1;
	struct timespec ts = { gap / 1000000000LL, gap % 1000000000LL };
	for (int i = 0; latency_mode ? i < LAT : keep_waking; i++) {
		nanosleep(&ts, NULL);
		if (latency_mode)
			samples[i] = now_ns(CLOCK_MONOTONIC);
		raw(__NR_write, wakefd, (long)&one, sizeof(one), 0, 0, 0);
	}
	return NULL;
}

static int run_lat(long gap_ns)
{
	latency_mode = 1;
	pthread_t writer;
	if (setup_epoll() ||
	    pthread_create(&writer, NULL, waker, (void *)(intptr_t)gap_ns))
		return 2;
	for (int i = 0; i < LAT; i++) {
		if (wait_epoll())
			return 3;
		samples[i] = now_ns(CLOCK_MONOTONIC) - samples[i];
	}
	pthread_join(writer, NULL);
	qsort(samples, LAT, sizeof(int64_t), cmp64);
	printf("wakeup_latency_gap_ms=%g\n", (double)gap_ns / 1000000.0);
	printf("wakeup_latency_p50_ns=%ld\n", (long)samples[LAT / 2]);
	printf("wakeup_latency_p95_ns=%ld\n", (long)samples[(LAT * 95) / 100]);
	return 0;
}

static int run_cpu(long window_ns)
{
	pthread_t thread;
	if (setup_epoll() ||
	    pthread_create(&thread, NULL, waker, (void *)(intptr_t)100000000LL))
		return 2;
	const int64_t wall0 = now_ns(CLOCK_MONOTONIC);
	const int64_t cpu0 = now_ns(CLOCK_PROCESS_CPUTIME_ID);
	do {
		if (wait_epoll())
			return 3;
	} while (now_ns(CLOCK_MONOTONIC) - wall0 < window_ns);
	const int64_t cpu1 = now_ns(CLOCK_PROCESS_CPUTIME_ID);
	const int64_t wall1 = now_ns(CLOCK_MONOTONIC);
	keep_waking = 0;
	pthread_join(thread, NULL);
	printf("blocked_wait_window_s=%.3f\n",
	       (double)(wall1 - wall0) / 1000000000.0);
	printf("blocked_wait_cpu_pct=%.3f\n",
	       100.0 * (double)(cpu1 - cpu0) / (double)(wall1 - wall0));
	return 0;
}

int main(int argc, char **argv)
{
	/* Unbuffered: visible over a pipe without stdbuf, which the seccomp
	 * agent cannot preload. */
	setvbuf(stdout, NULL, _IONBF, 0);
	if (argc > 1 && strcmp(argv[1], "lat") == 0)
		return run_lat((argc > 2 ? strtol(argv[2], NULL, 10) : 5) *
			       1000000L);
	if (argc > 1 && strcmp(argv[1], "cpu") == 0)
		return run_cpu((argc > 2 ? strtol(argv[2], NULL, 10) : 3) *
			       1000000000LL);
	if (argc > 1) {
		fprintf(stderr, "usage: %s [cpu [seconds] | lat [gap-ms]]\n",
			argv[0]);
		return 1;
	}
	return run_cpu(3000000000LL);
}
