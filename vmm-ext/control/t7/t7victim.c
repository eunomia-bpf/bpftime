// T7 victim: calls hot() in a tight loop.
// argv[1] (optional) = thread name (comm), so A and B differ only by name.
// SIGUSR1 starts counting, SIGUSR2 stops and prints "<calls_per_sec>" then exits.
#define _GNU_SOURCE
#include <signal.h>
#include <sys/prctl.h>
#include <stdio.h>
#include <time.h>
#include <unistd.h>

static volatile sig_atomic_t state; // 0 warmup, 1 counting, 2 done
static void on_usr1(int s) { state = 1; }
static void on_usr2(int s) { state = 2; }

__attribute__((noinline)) int hot(int x)
{
	__asm__ volatile("" ::: "memory");
	return x + 1;
}

static double now(void)
{
	struct timespec ts;
	clock_gettime(CLOCK_MONOTONIC, &ts);
	return ts.tv_sec + ts.tv_nsec / 1e9;
}

int main(int argc, char **argv)
{
	if (argc > 1)
		prctl(PR_SET_NAME, argv[1]);
	signal(SIGUSR1, on_usr1);
	signal(SIGUSR2, on_usr2);
	unsigned long long n = 0;
	int x = 0;
	while (state == 0)
		x = hot(x);
	double t0 = now();
	while (state == 1) {
		x = hot(x);
		n++;
	}
	printf("%.0f\n", n / (now() - t0));
	return x == 42; // keep x alive
}
