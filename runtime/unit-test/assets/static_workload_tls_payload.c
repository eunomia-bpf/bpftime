#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <sys/syscall.h>
#include <unistd.h>

static __thread volatile uintptr_t marker
	__attribute__((tls_model("initial-exec"))) = 0x12345678;

static uintptr_t read_tls(int **error_location)
{
	*error_location = &errno;
	return marker;
}

__attribute__((constructor)) static void report_tls(void)
{
	uintptr_t report[] = { (uintptr_t)read_tls, marker, (uintptr_t)&errno };
	int fd = syscall(SYS_openat, AT_FDCWD, "static-tls-report",
			 O_CREAT | O_EXCL | O_WRONLY | O_CLOEXEC, 0600);
	if (fd >= 0) {
		(void)syscall(SYS_write, fd, report, sizeof(report));
		(void)syscall(SYS_close, fd);
	}
}

/* Reuse the static loader's existing fixture-library entry ABI. */
void bpftime_syscall_server_main(const char *data, int *resident, void *state)
{
	(void)data;
	(void)state;
	if (resident)
		*resident = 1;
}
