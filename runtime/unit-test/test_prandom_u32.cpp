/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <sys/wait.h>
#include <unistd.h>
extern "C" uint64_t bpftime_get_prandom_u32();
// Two children inherit the same parent PRNG state: independent re-seeding after
// fork must make their streams differ, while host rand() stays undisturbed.
TEST_CASE(
	"bpf_get_prandom_u32 varies, leaves host rand() alone, re-seeds after fork",
	"[helpers][prandom]")
{
	srand(12345);
	const int first = rand();
	uint32_t seed[8];
	for (uint32_t &v : seed)
		v = static_cast<uint32_t>(bpftime_get_prandom_u32());
	srand(12345);
	REQUIRE(rand() == first);
	REQUIRE((seed[0] != seed[1] || seed[1] != seed[2]));
	int pipefd[2];
	REQUIRE(pipe(pipefd) == 0);
	uint32_t seq[2][8];
	for (int c = 0; c < 2; ++c) {
		pid_t pid = fork();
		REQUIRE(pid >= 0);
		if (pid == 0) {
			uint32_t drawn[8];
			for (uint32_t &v : drawn)
				v = static_cast<uint32_t>(
					bpftime_get_prandom_u32());
			_exit(write(pipefd[1], drawn, sizeof(drawn)) !=
			      (ssize_t)sizeof(drawn));
		}
		REQUIRE(read(pipefd[0], seq[c], sizeof(seq[c])) ==
			(ssize_t)sizeof(seq[c]));
		int st = 0;
		REQUIRE(waitpid(pid, &st, 0) == pid);
		REQUIRE(WIFEXITED(st));
		REQUIRE(WEXITSTATUS(st) == 0);
	}
	REQUIRE(memcmp(seq[0], seq[1], sizeof(seq[0])) != 0);
}
