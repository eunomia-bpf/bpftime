// Print CLOCK_MONOTONIC in ns (bash has no monotonic clock builtin).
// Without args: print now. With "sleep_until <ns>": clock_nanosleep to an absolute deadline.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
int main(int argc, char **argv)
{
	struct timespec ts;
	if (argc == 3 && !strcmp(argv[1], "sleep_until")) {
		long long t = atoll(argv[2]);
		ts.tv_sec = t / 1000000000LL;
		ts.tv_nsec = t % 1000000000LL;
		while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, NULL))
			;
		return 0;
	}
	clock_gettime(CLOCK_MONOTONIC, &ts);
	printf("%lld\n", ts.tv_sec * 1000000000LL + ts.tv_nsec);
	return 0;
}
