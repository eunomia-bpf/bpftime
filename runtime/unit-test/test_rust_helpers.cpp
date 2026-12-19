/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 *
 * Characterization tests for the pure helper logic moved into the
 * panic-free no_std Rust runtime crate (runtime/src/helpers.rs). They exercise
 * the same C ABI the BPF helper table dispatches to, so a divergence between
 * the Rust core and the historical C++ behavior fails here.
 */
#include "catch2/catch_test_macros.hpp"
#include <cstdint>
#include <cstring>
#include <climits>

extern "C" {
int64_t bpftime_csum_diff(const void *from, int from_size, const void *to,
			  int to_size, int seed);
long bpftime_strtol(const char *buf, uint32_t size, uint64_t flags);
unsigned long bpftime_strtoul(const char *buf, uint32_t size, uint64_t flags);
long bpftime_strncmp(const char *s1, uint64_t s1_sz, const char *s2);
}

TEST_CASE("bpf_csum_diff keeps the historical accumulation contract",
	  "[helpers][rust][csum]")
{
	// Buffer sizes must be multiples of four.
	uint8_t bad[2] = { 1, 2 };
	REQUIRE(bpftime_csum_diff(bad, 2, nullptr, 0, 0) == -EINVAL);
	REQUIRE(bpftime_csum_diff(nullptr, 0, bad, 2, 0) == -EINVAL);

	// Empty buffers return the seed unchanged.
	REQUIRE(bpftime_csum_diff(nullptr, 0, nullptr, 0, 7) == 7);

	// The "to" side adds raw 16-bit words in host byte order.
	uint8_t to[4] = { 1, 0, 2, 0 };
	REQUIRE(bpftime_csum_diff(nullptr, 0, to, 4, 0) == 1 + 2);

	// The "from" side adds the one's complement of each word.
	uint8_t from[4] = { 0, 1, 0, 2 };
	REQUIRE(bpftime_csum_diff(from, 4, nullptr, 0, 0) ==
		(uint16_t)~0x0100 + (uint16_t)~0x0200);

	// A negative accumulator is reported as -EINVAL, including a seed
	// that starts below zero.
	REQUIRE(bpftime_csum_diff(nullptr, 0, nullptr, 0, INT_MIN) == -EINVAL);
}

TEST_CASE("bpf_strtol parses like kstrtol with auto base detection",
	  "[helpers][rust][strtol]")
{
	REQUIRE(bpftime_strtol("123", 4, 0) == 123);
	REQUIRE(bpftime_strtol("-42", 4, 0) == -42);
	REQUIRE(bpftime_strtol("0x1f", 5, 0) == 31);
	REQUIRE(bpftime_strtol("010", 4, 0) == 8);

	// The whole buffer must be consumed; trailing garbage is -EINVAL.
	REQUIRE(bpftime_strtol("12x", 4, 0) == -EINVAL);
	// Any flag is rejected for the signed variant.
	REQUIRE(bpftime_strtol("123", 4, 1) == -EINVAL);
	// Magnitude outside the signed long range is -ERANGE. Sizes include
	// the terminating NUL, as the helper's bounded NUL scan requires.
	REQUIRE(bpftime_strtol("99999999999999999999999", 24, 0) == -ERANGE);
	REQUIRE(bpftime_strtol("-99999999999999999999999", 25, 0) == -ERANGE);
}

TEST_CASE("bpf_strtoul honors the skip-space flag and wraps negatives",
	  "[helpers][rust][strtoul]")
{
	constexpr uint64_t SKIP_SPACE = 1ULL << 2;

	REQUIRE(bpftime_strtoul("77", 3, 0) == 77UL);
	REQUIRE(bpftime_strtoul("0xff", 5, 0) == 255UL);
	// Leading whitespace needs the explicit flag.
	REQUIRE(bpftime_strtoul("  77", 5, SKIP_SPACE) == 77UL);
	REQUIRE(bpftime_strtoul("  77", 5, 0) == (unsigned long)-EINVAL);
	// Negative input wraps modulo 2^N as in the kernel helper.
	REQUIRE(bpftime_strtoul("-1", 3, 0) == ULONG_MAX);
	// Unknown flag bits are rejected.
	REQUIRE(bpftime_strtoul("77", 3, ~SKIP_SPACE) ==
		(unsigned long)-EINVAL);
	REQUIRE(bpftime_strtoul("99999999999999999999999", 24, 0) ==
		(unsigned long)-ERANGE);
}

TEST_CASE("bpf_strncmp is bounded and NUL-aware",
	  "[helpers][rust][strncmp]")
{
	REQUIRE(bpftime_strncmp("abc", 3, "abc") == 0);
	REQUIRE(bpftime_strncmp("abc", 3, "abd") < 0);
	REQUIRE(bpftime_strncmp("abd", 3, "abc") > 0);
	// A NUL inside the size bound ends the comparison.
	REQUIRE(bpftime_strncmp("ab\0z", 4, "ab\0q") == 0);
	// Only s1_sz bytes participate.
	REQUIRE(bpftime_strncmp("abc", 2, "abd") == 0);
}
