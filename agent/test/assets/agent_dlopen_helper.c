/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int (*target_fn_t)(int);

static target_fn_t load_target(const char *path)
{
	void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
	return h ? (target_fn_t)dlsym(h, "bpftime_dlopen_target_func") : NULL;
}

int main(int argc, char **argv)
{
	if (argc != 2)
		return 64;
	const char *lib_path = argv[1];
	alarm(30);
	/* Even with a uprobe registered in SHM before exec, the unmapped DSO must
	 * not be force-loaded into /proc/self/maps at startup. */
	FILE *maps = fopen("/proc/self/maps", "r");
	if (!maps)
		return 66;
	char line[4096];
	while (fgets(line, sizeof(line), maps)) {
		if (strstr(line, lib_path))
			return 67;
	}
	fclose(maps);
	if (getpgid(0) < 0)
		return 68;
	puts("ready");
	fflush(stdout);

	target_fn_t fn = NULL;
	char step = 0;
	while (read(STDIN_FILENO, &step, 1) == 1 && step != 'q') {
		if (step == 'u') {
			const char *used = getenv("BPFTIME_USED");
			puts(used ? used : "unset");
			fflush(stdout);
			continue;
		}
		if (step == 'n') {
			/* By bare name: found through this program's RUNPATH. */
			errno = EDOM;
			fn = load_target(strrchr(lib_path, '/') + 1);
			if (!fn || errno != EDOM)
				return 74;
		}
		if (step == 'l' || step == 'f') {
			if (step == 'l' && !(fn = load_target(lib_path)))
				return 69;
			int listener = -1;
			for (int fd = 3; fd < 32; fd++) {
				int listening;
				socklen_t len = sizeof(listening);
				if (!getsockopt(fd, SOL_SOCKET, SO_ACCEPTCONN,
						&listening, &len) && listening)
					listener = fd;
			}
			pid_t child = fork();
			if (child < 0)
				return 70;
			if (child == 0) {
				alarm(5);
				if (listener >= 0 && fcntl(listener, F_GETFD) != -1)
					_exit(75);
				fn = load_target(lib_path);
				if (step == 'l')
					_exit(fn ? 0 : 71);
				if (!fn || fn(10) != 11 || getpgid(0) < 0)
					return 71;
				/* Keep the child live for PID checks. Its parent
				 * waits below while it handles the next command. */
				printf("%d\n", getpid());
				fflush(stdout);
				continue;
			}
			int status = 0;
			if (waitpid(child, &status, 0) != child ||
			    !WIFEXITED(status) || WEXITSTATUS(status) != 0)
				return 72;
		}
		if (step != 'f' && (!fn || fn(10) != 11 || getpgid(0) < 0))
			return 73;
		puts("done");
		fflush(stdout);
	}
	return 0;
}
