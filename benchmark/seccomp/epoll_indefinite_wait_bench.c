/* SPDX-License-Identifier: MIT
 *
 * A/B micro-benchmark for rootless seccomp epoll_wait handling.
 * Run under LD_PRELOAD=libbpftime-syscall-server.so BPFTIME_GO_SECCOMP=1
 * against two builds (master vs PR), same machine, same arguments.
 *
 * Part 1: CPU time burned while blocked in indefinite epoll_pwait(-1)
 *         over a fixed wall window (woken periodically by an eventfd).
 * Part 2: wakeup latency from eventfd write to epoll return, sampled.
 *
 * All waits and the eventfd write go through raw syscalls so they cross
 * the installed seccomp filter exactly like the Go production path.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

static int epfd;
static int wakefd;
static volatile int stop;

static long raw(long nr, long a1, long a2, long a3, long a4, long a5,
		long a6)
{
	long ret;
	register long r10 __asm__("r10") = a4;
	register long r8 __asm__("r8") = a5;
	register long r9 __asm__("r9") = a6;
	__asm__ volatile("syscall"
			 : "=a"(ret)
			 : "a"(nr), "D"(a1), "S"(a2), "d"(a3), "r"(r10),
			   "r"(r8), "r"(r9)
			 : "rcx", "r11", "memory");
	if ((unsigned long)ret > -4096UL) {
		errno = (int)-ret;
		return -1;
	}
	return ret;
}

static int64_t now_ns(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int64_t cpu_us(void)
{
	struct rusage ru;
	getrusage(RUSAGE_SELF, &ru);
	return (int64_t)ru.ru_utime.tv_sec * 1000000 + ru.ru_utime.tv_usec +
	       (int64_t)ru.ru_stime.tv_sec * 1000000 + ru.ru_stime.tv_usec;
}

static int cmp_i64(const void *a, const void *b)
{
	int64_t x = *(const int64_t *)a, y = *(const int64_t *)b;
	return (x > y) - (x < y);
}

/* Periodically wakes the indefinite wait so the window covers real
 * block/wake cycles instead of one long sleep. */
static void *periodic_waker(void *arg)
{
	int64_t window_ns = *(int64_t *)arg;
	int64_t deadline = now_ns() + window_ns;
	uint64_t one = 1;
	while (now_ns() < deadline) {
		struct timespec ts = {0, 100 * 1000000L};
		nanosleep(&ts, NULL);
		if (raw(__NR_write, wakefd, (long)&one, sizeof(one), 0, 0,
			 0) < 0)
			perror("write eventfd");
	}
	return NULL;
}

/* Latency sampler: main waits, writer records t0 immediately before the
 * write, main records t1 on return. */
#define LAT_SAMPLES 200
static int64_t lat_t0[LAT_SAMPLES];
static int64_t lat_t1[LAT_SAMPLES];

static void *latency_writer(void *arg)
{
	(void)arg;
	struct timespec gap = {0, 5 * 1000000L};
	uint64_t one = 1;
	for (int i = 0; i < LAT_SAMPLES; i++) {
		nanosleep(&gap, NULL);
		lat_t0[i] = now_ns();
		if (raw(__NR_write, wakefd, (long)&one, sizeof(one), 0, 0,
			 0) < 0)
			perror("lat write");
	}
	return NULL;
}

int main(int argc, char **argv)
{
	int window_ms = argc > 1 ? atoi(argv[1]) : 3000;
	if (window_ms <= 0)
		window_ms = 3000;

	epfd = (int)raw(__NR_epoll_create1, 0, 0, 0, 0, 0, 0);
	wakefd = eventfd(0, EFD_CLOEXEC);
	if (epfd < 0 || wakefd < 0) {
		perror("setup");
		return 2;
	}
	struct epoll_event ev = {.events = EPOLLIN, .data.fd = wakefd};
	if (epoll_ctl(epfd, EPOLL_CTL_ADD, wakefd, &ev) != 0) {
		perror("epoll_ctl");
		return 2;
	}

	/* Part 1: blocked-wait CPU cost. */
	int64_t window_ns = (int64_t)window_ms * 1000000LL;
	pthread_t waker;
	pthread_create(&waker, NULL, periodic_waker, &window_ns);
	int64_t cpu0 = cpu_us();
	int64_t t0 = now_ns();
	struct epoll_event evs[4];
	while (now_ns() - t0 < window_ns) {
		long rc = raw(__NR_epoll_pwait, epfd, (long)evs, 4, -1, 0,
			      0);
		if (rc < 0 && errno != EINTR) {
			perror("blocked epoll_pwait");
			return 3;
		}
		eventfd_t v;
		eventfd_read(wakefd, &v);
	}
	int64_t elapsed_ns = now_ns() - t0;
	int64_t cpu_delta = cpu_us() - cpu0;
	pthread_join(waker, NULL);
	double cpu_pct = 100.0 * (double)cpu_delta /
			((double)elapsed_ns / 1000.0);
	printf("blocked_wait_cpu_us=%" PRId64 "\n", cpu_delta);
	printf("blocked_wait_window_ms=%.1f\n",
	       (double)elapsed_ns / 1000000.0);
	printf("blocked_wait_cpu_pct=%.3f\n", cpu_pct);

	/* Part 2: wakeup latency. */
	pthread_t lw;
	pthread_create(&lw, NULL, latency_writer, NULL);
	for (int i = 0; i < LAT_SAMPLES; i++) {
		long rc = raw(__NR_epoll_pwait, epfd, (long)evs, 4, -1, 0,
			      0);
		if (rc < 0 && errno != EINTR) {
			perror("latency epoll_pwait");
			return 4;
		}
		lat_t1[i] = now_ns();
		eventfd_t v;
		eventfd_read(wakefd, &v);
	}
	pthread_join(lw, NULL);

	int64_t samples[LAT_SAMPLES];
	int64_t sum = 0;
	for (int i = 0; i < LAT_SAMPLES; i++) {
		samples[i] = lat_t1[i] - lat_t0[i];
		sum += samples[i];
	}
	qsort(samples, LAT_SAMPLES, sizeof(int64_t), cmp_i64);
	printf("wakeup_latency_n=%d\n", LAT_SAMPLES);
	printf("wakeup_latency_mean_ns=%" PRId64 "\n", sum / LAT_SAMPLES);
	printf("wakeup_latency_min_ns=%" PRId64 "\n", samples[0]);
	printf("wakeup_latency_p50_ns=%" PRId64 "\n",
	       samples[LAT_SAMPLES / 2]);
	printf("wakeup_latency_p95_ns=%" PRId64 "\n",
	       samples[(LAT_SAMPLES * 95) / 100]);
	printf("wakeup_latency_max_ns=%" PRId64 "\n",
	       samples[LAT_SAMPLES - 1]);

	close(wakefd);
	close(epfd);
	return 0;
}
