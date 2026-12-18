/* SPDX-License-Identifier: MIT
 *
 * Frida 17 maps an injected library with its own ELF mapper. That mapper
 * cannot bind TLS imports (the agent's libstdc++ _ZSt11__once_call), and a
 * library it maps is outside the target libc's link map. The CLI therefore
 * injects only this library (no TLS, libc imports only). It loads the agent
 * with the target's dlopen, as Frida 16 did, and runs its Frida entry.
 *
 * data is "<length of library path>:<library path><agent data>".
 */
#include <dlfcn.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

__attribute__((visibility("default"))) void
bpftime_frida_bootstrap(const char *data, int *stay_resident)
{
	char path[PATH_MAX], *end;
	unsigned long length = strtoul(data, &end, 10);
	*stay_resident = 0;
	if (*end != ':' || length == 0 || length >= sizeof(path) ||
	    strnlen(end + 1, length) != length) {
		fprintf(stderr, "bpftime: invalid injection request\n");
		return;
	}
	memcpy(path, end + 1, length);
	path[length] = '\0';
	void *library = dlopen(path, RTLD_LAZY);
	if (!library) {
		fprintf(stderr, "bpftime: %s\n", dlerror());
		return;
	}
	void (*entry)(const char *, int *) =
		(void (*)(const char *, int *))dlsym(library,
						     "bpftime_agent_main");
	int resident = 0;
	if (entry)
		entry(end + 1 + length, &resident);
	else
		fprintf(stderr, "bpftime: %s\n", dlerror());
	if (!resident)
		dlclose(library);
}

__attribute__((visibility("default"))) void
bpftime_static_loader_bootstrap(const char *server_path, int *stay_resident)
{
	*stay_resident = 1;
	if (!dlopen(server_path, RTLD_NOW))
		fprintf(stderr, "bpftime: static loader: %s\n", dlerror());
}
