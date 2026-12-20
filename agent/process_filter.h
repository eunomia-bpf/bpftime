#pragma once

#include <stdbool.h>
#include <string.h>
#if defined(__linux__)
#include <errno.h>
#include <unistd.h>
#ifndef _GNU_SOURCE
extern char *program_invocation_short_name;
#endif
#elif defined(__APPLE__)
#include <stdlib.h>
#endif

static inline const char *process_basename(const char *path)
{
	const char *slash = path ? strrchr(path, '/') : NULL;
	return slash ? slash + 1 : path;
}

// Linux appends " (deleted)" to /proc/self/exe for an unlinked executable.
static inline const char *process_exe_basename(char *path)
{
	const char marker[] = " (deleted)";
	size_t len = strlen(path), suffix = sizeof(marker) - 1;
	if (len >= suffix && !memcmp(path + len - suffix, marker, suffix))
		path[len - suffix] = '\0';
	return process_basename(path);
}

// Match whole comma-separated tokens, trimming only spaces and tabs.
static inline bool process_name_in_list(const char *name, const char *list)
{
	if (!list || !*list || !name || !*name)
		return false;
	size_t len = strlen(name);
	while (*list) {
		const char *token = list + strspn(list, ", \t");
		size_t n = strcspn(token, ",");
		list = token + n;
		while (n && (token[n - 1] == ' ' || token[n - 1] == '\t'))
			--n;
		if (n == len && !memcmp(token, name, len))
			return true;
	}
	return false;
}

// Deny wins. A nonempty allow list must match at least one basename.
static inline bool process_filter_skips(const char *deny, const char *allow,
					const char *argv0, const char *exe)
{
	if (process_name_in_list(argv0, deny) ||
	    process_name_in_list(exe, deny))
		return true;
	return allow && *allow && !process_name_in_list(argv0, allow) &&
	       !process_name_in_list(exe, allow);
}

// Skip name discovery entirely when no filter is set. On musl, libc only
// initializes its program name after the interposer has received argv[0].
static inline bool skip_current_process(const char *deny, const char *allow,
					const char *argv0)
{
	if ((!deny || !*deny) && (!allow || !*allow))
		return false;
	const char *exe = NULL;
#if defined(__linux__)
	argv0 = argv0 ? process_basename(argv0) : program_invocation_short_name;
	char path[4096];
	ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
	if (n > 0) {
		path[n] = '\0';
		exe = process_exe_basename(path);
	}
#elif defined(__APPLE__)
	if (!argv0)
		argv0 = getprogname();
#endif
	return process_filter_skips(deny, allow, argv0, exe);
}
