/* SPDX-License-Identifier: MIT */
#ifndef USM_FILE_DENY_H
#define USM_FILE_DENY_H

/* Paths are compared exactly, up to PATH_KEY_LEN - 1 bytes. */
#define PATH_KEY_LEN 64

struct path_key {
	char path[PATH_KEY_LEN];
};

#endif
