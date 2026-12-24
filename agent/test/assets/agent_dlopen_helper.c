/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int (*target_fn_t)(int);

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

	target_fn_t fn = NULL;
	const char *reply = "ready";
	for (;;) {
		puts(reply);
		fflush(stdout);
		char step;
		if (read(STDIN_FILENO, &step, 1) != 1 || step == 'q')
			return 0;

		reply = "done";
		if (step == 'f') {
			pid_t child = fork();
			if (child < 0)
				return 70;
			if (child)
				return 0;
			alarm(10);
			if (getpgid(0) < 0)
				return 68;
			continue;
		}
		if (step == 'u') {
			const char *used = getenv("BPFTIME_USED");
			reply = used ? used : "unset";
			continue;
		}
		if (step == 'n' || step == 'l') {
			const char *path = lib_path;
			if (step == 'n') {
				/* By bare name: found through this program's RUNPATH. */
				const char *slash = strrchr(lib_path, '/');
				path = slash ? slash + 1 : lib_path;
				errno = EDOM;
			}
			void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
			if (!handle)
				return step == 'n' ? 74 : 69;
			if (step == 'n' && errno != EDOM)
				return 74;
			fn = (target_fn_t)dlsym(handle, "bpftime_dlopen_target_func");
		}
		if (step == 'l') {
			pid_t child = fork();
			if (child < 0)
				return 70;
			if (child == 0) {
				alarm(5);
				void *h = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
				_exit(h ? 0 : 71);
			}
			int status = 0;
			if (waitpid(child, &status, 0) != child ||
			    !WIFEXITED(status) || WEXITSTATUS(status) != 0)
				return 72;
		}
		if (!fn || fn(10) != 11 || getpgid(0) < 0)
			return 73;
	}
}
