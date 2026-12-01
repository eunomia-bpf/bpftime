#include <errno.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>

static __thread volatile uintptr_t host_marker = 0xcafebabe;
static uintptr_t (*callback)(int **);
static uintptr_t expected;

static void *check_thread(void *label)
{
	int *guest_errno = NULL;
	errno = EDOM;
	uintptr_t value = callback(&guest_errno);
	int host_ok = host_marker == 0xcafebabe && errno == EDOM;
	printf("%s callback_tls=%" PRIxPTR " expected=%" PRIxPTR
	       " guest_errno=%p host_errno=%p host_state_ok=%d\n",
	       (char *)label, value, expected, (void *)guest_errno,
	       (void *)&errno, host_ok);
	fflush(stdout);
	return (void *)(uintptr_t)(value != expected || !host_ok);
}

int main(void)
{
	uintptr_t report[3];
	FILE *file = fopen("static-tls-report", "rb");
	if (!file || fread(report, sizeof(report), 1, file) != 1) {
		perror("static-tls-report");
		return 3;
	}
	fclose(file);
	callback = (uintptr_t (*)(int **))report[0];
	expected = report[1];
	printf("constructor_tls=%" PRIxPTR " constructor_errno=%p\n",
	       expected, (void *)report[2]);
	if (expected != 0x12345678)
		return 3;
	int bad = (uintptr_t)check_thread("main");
	pthread_t thread;
	if (pthread_create(&thread, NULL, check_thread, "pthread") != 0)
		return 3;
	void *result;
	if (pthread_join(thread, &result) != 0)
		return 3;
	return bad | (uintptr_t)result;
}
