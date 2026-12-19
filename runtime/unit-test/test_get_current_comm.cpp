/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits.h>
#include <string>
#include <unistd.h>

extern "C" uint64_t bpftime_get_current_comm(uint64_t buf, uint64_t size,
					     uint64_t, uint64_t, uint64_t);
extern "C" void bpftime_copy_comm(char *buf, size_t size, const char *comm);

// The runtime test binary links -Wl,--wrap=malloc/calloc/realloc globally, so
// these pass-through symbols must be defined for the link to succeed.
extern "C" {
void *__real_malloc(size_t) noexcept;
void *__real_calloc(size_t, size_t) noexcept;
void *__real_realloc(void *, size_t) noexcept;
void *__wrap_malloc(size_t n) noexcept
{
	return __real_malloc(n);
}
void *__wrap_calloc(size_t a, size_t b) noexcept
{
	return __real_calloc(a, b);
}
void *__wrap_realloc(void *p, size_t n) noexcept
{
	return __real_realloc(p, n);
}
}

static std::string current_exe_basename()
{
	char path[PATH_MAX];
	auto len = readlink("/proc/self/exe", path, sizeof(path) - 1);
	REQUIRE(len > 0);
	path[len] = 0;
	std::string full(path);
	return full.substr(full.find_last_of('/') + 1);
}

TEST_CASE("bpf_get_current_comm returns the basename and always NUL-terminates",
	  "[helpers][comm]")
{
	const auto expected = current_exe_basename();
	char comm[256];
	std::memset(comm, 0x5a, sizeof(comm));
	REQUIRE(bpftime_get_current_comm(reinterpret_cast<uint64_t>(comm),
					 sizeof(comm), 0, 0, 0) == 0);
	REQUIRE(std::strlen(comm) < sizeof(comm));
	REQUIRE(std::string(comm) == expected);
	char again[256]; // Repeated calls stay consistent when served from the
			 // BSS cache.
	REQUIRE(bpftime_get_current_comm(reinterpret_cast<uint64_t>(again),
					 sizeof(again), 0, 0, 0) == 0);
	REQUIRE(std::string(again) == expected);
	char small[8];
	std::memset(small, 0x5a, sizeof(small));
	REQUIRE(bpftime_get_current_comm(reinterpret_cast<uint64_t>(small),
					 sizeof(small), 0, 0, 0) == 0);
	REQUIRE(small[sizeof(small) - 1] == '\0'); // Kernel semantics: truncate
						   // to size-1, force NUL.
	const size_t prefix = std::min(sizeof(small) - 1, expected.size());
	REQUIRE(std::memcmp(small, expected.data(), prefix) == 0);
	REQUIRE(std::strlen(small) == prefix);
}

TEST_CASE("bpftime_copy_comm matches kernel comm-copy semantics",
	  "[helpers][comm]")
{
	char buf[16];
	std::memset(buf, 0x5a, sizeof(buf));
	bpftime_copy_comm(buf, sizeof(buf), "short");
	REQUIRE(std::string(buf) == "short");
	REQUIRE(buf[5] == '\0');
	REQUIRE(buf[6] == '\0'); // strncpy zero-pads the remaining tail.
	const char long_name[] =
		"bpftime-runtime-comm-reentry-probe-0123456789abcdef";
	char small[8];
	std::memset(small, 0x5a, sizeof(small));
	bpftime_copy_comm(small, sizeof(small), long_name);
	REQUIRE(std::memcmp(small, long_name, sizeof(small) - 1) == 0);
	REQUIRE(small[sizeof(small) - 1] == '\0');
	REQUIRE(std::strlen(small) == sizeof(small) - 1);
	char one[1] = { static_cast<char>(0x5a) };
	bpftime_copy_comm(one, sizeof(one), "name");
	REQUIRE(one[0] == '\0'); // size == 1: only the terminator fits.
	char zero[4], sentinel[4];
	std::memset(zero, 0x5a, sizeof(zero));
	std::memset(sentinel, 0x5a, sizeof(sentinel));
	bpftime_copy_comm(zero, 0, "name");
	REQUIRE(std::memcmp(zero, sentinel, sizeof(zero)) == 0); // size == 0:
								 // destination
								 // untouched.
}
