/* SPDX-License-Identifier: MIT
 *
 * Opens a denied and an allowed file once a second and reports the result.
 */
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static const char *try_open(const char *path)
{
	int fd = open(path, O_RDONLY);

	if (fd >= 0) {
		close(fd);
		return "ok";
	}
	return errno == EPERM ? "EPERM" : strerror(errno);
}

int main(void)
{
	setvbuf(stdout, NULL, _IOLBF, 0);
	while (1) {
		const char *denied = try_open("/etc/passwd");
		const char *allowed = try_open("/proc/self/stat");

		printf("/etc/passwd: %s, /proc/self/stat: %s\n",
		       denied, allowed);
		sleep(1);
	}
	return 0;
}
