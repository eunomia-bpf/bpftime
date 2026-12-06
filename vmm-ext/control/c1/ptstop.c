// ptstop <tid> <ms>: ptrace-stop ONE thread (PTRACE_SEIZE + PTRACE_INTERRUPT)
// for <ms> milliseconds, then let it go. Other threads keep running.
// Used to check what a guest sees when only QEMU's main-loop thread is stopped,
// which is what Frida's injection does during `bpftime attach`.
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ptrace.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

int main(int argc, char **argv)
{
	if (argc < 3) {
		fprintf(stderr, "usage: %s <tid> <ms>\n", argv[0]);
		return 1;
	}
	pid_t tid = atoi(argv[1]);
	int ms = atoi(argv[2]);
	struct timespec a, b;
	if (ptrace(PTRACE_SEIZE, tid, 0, 0) || ptrace(PTRACE_INTERRUPT, tid, 0, 0)) {
		perror("ptrace");
		return 1;
	}
	waitpid(tid, NULL, __WALL);
	clock_gettime(CLOCK_MONOTONIC, &a);
	usleep(ms * 1000);
	ptrace(PTRACE_DETACH, tid, 0, 0);
	clock_gettime(CLOCK_MONOTONIC, &b);
	printf("%lld %lld\n", a.tv_sec * 1000000000LL + a.tv_nsec,
	       b.tv_sec * 1000000000LL + b.tv_nsec);
	return 0;
}
