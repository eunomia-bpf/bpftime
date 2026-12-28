/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

typedef int (*target_fn_t)(int);

static void *call_target(void *arg)
{
	target_fn_t *target_fn = arg;
	return (*target_fn)(10) == 11 ? NULL : arg;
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

	target_fn_t fn = NULL;
	setbuf(stdout, NULL);
	puts("ready");
	char step;
	while (read(STDIN_FILENO, &step, 1) == 1 && step != 'q') {
		if (step == 'u') {
			const char *used = getenv("BPFTIME_USED");
			puts(used ? used : "unset");
			continue;
		}
		if (step == 'd' || step == 'r') {
			void (*ctrl)(const char *) = dlsym(RTLD_DEFAULT, "bpftime_agent_control");
			if (!ctrl)
				return 75;
			ctrl(step == 'd' ? "detach" : "force_reinit=1");
			puts("done");
			continue;
		}

		if (step == 'o') {
			/* Call dlopen from a shared library using caller $ORIGIN/sub RUNPATH. */
			void *caller = dlopen(lib_path, RTLD_NOW | RTLD_LOCAL);
			if (!caller)
				return 76;
			int (*open_rel)(void) = (int (*)(void))dlsym(caller, "bpftime_open_relative_target");
			if (!open_rel || open_rel() != 11)
				return 77;
			puts("done");
			continue;
		}
		if (step == 'n' || step == 'l') {
			/* By bare name: found through this program's RUNPATH. */
			const char *slash = strrchr(lib_path, '/');
			const char *path = step == 'n' && slash ? slash + 1 : lib_path;
			if (step == 'n')
				errno = EDOM;
			void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
			if (!handle || (step == 'n' && errno != EDOM))
				return step == 'n' ? 74 : 69;
			fn = (target_fn_t)dlsym(handle, "bpftime_dlopen_target_func");
		}
		if (step == 'l' || step == 'f') {
			pid_t child = fork();
			if (child < 0)
				return 70;
			if (step == 'f') {
				if (child)
					return 0;
				alarm(10);
			} else if (!child) {
				alarm(5);
				_exit(dlopen(lib_path, RTLD_NOW | RTLD_LOCAL) ? 0 : 71);
			} else {
				int status;
				if (waitpid(child, &status, 0) != child ||
				    !WIFEXITED(status) || WEXITSTATUS(status) != 0)
					return 72;
			}
		}
		if (step == 't') {
			pthread_t thread;
			void *result;
			if (!fn || pthread_create(&thread, NULL, call_target, &fn) ||
			    pthread_join(thread, &result) || result)
				return 73;
			puts("done");
			continue;
		}
		if (step != 'f' && (!fn || fn(10) != 11))
			return 73;
		if (getpgid(0) < 0)
			return step == 'f' ? 68 : 73;
		puts("done");
	}
	return 0;
}
