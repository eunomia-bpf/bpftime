// SPDX-License-Identifier: (LGPL-2.1 OR BSD-2-Clause)
/* Calls malloc (seen by the uprobe in bpftime) and unlinks a file (seen by
 * the kprobe in the kernel) once every 100 ms. */
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(void)
{
	char path[64];

	snprintf(path, sizeof(path), "/tmp/bpftime-mixed-%d", getpid());
	for (;;) {
		void *p = malloc(1024);
		int fd = open(path, O_CREAT | O_WRONLY, 0600);

		if (fd >= 0)
			close(fd);
		unlink(path);
		printf("pid %d: malloc and unlink\n", getpid());
		fflush(stdout);
		free(p);
		usleep(100 * 1000);
	}
	return 0;
}
