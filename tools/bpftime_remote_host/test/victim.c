/* SPDX-License-Identifier: MIT
 * End-to-end victim workload exporting noinline compute().
 */
#include <stdio.h>
#include <unistd.h>

#if defined(__APPLE__)
#define EXPORT __attribute__((noinline, visibility("default")))
#else
#define EXPORT __attribute__((noinline, noclone))
#endif

EXPORT long compute(long a, long b)
{
	long r = a * 3 + b;
	__asm__ volatile("" : "+r"(r));
	return r;
}

int main(void)
{
	printf("pid=%d\n", (int)getpid());
	fflush(stdout);
	for (;;) {
		(void)compute(100, 7);
		usleep(20 * 1000);
	}
}
