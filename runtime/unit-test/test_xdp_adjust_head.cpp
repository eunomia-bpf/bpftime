/* SPDX-License-Identifier: MIT */
#include "catch2/catch_test_macros.hpp"
#include <bpftime_runtime_rs.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <vector>
// Packet with a ramp payload placed `headroom` bytes inside its buffer.
struct fixture {
	std::vector<uint8_t> buf;
	XdpMd xdp{};
	explicit fixture(size_t headroom, size_t len) : buf(headroom + len + 64)
	{
		for (size_t i = 0; i < buf.size(); i++)
			buf[i] = (uint8_t)(i % 251);
		xdp.buffer_start = (uint64_t)(uintptr_t)buf.data();
		xdp.buffer_end = xdp.buffer_start + buf.size();
		xdp.data = xdp.buffer_start + headroom;
		xdp.data_end = xdp.data + len;
	}
	const uint8_t *payload() const
	{
		return (const uint8_t *)(uintptr_t)xdp.data;
	}
	size_t len() const
	{
		return (size_t)(xdp.data_end - xdp.data);
	}
};
TEST_CASE("xdp_adjust_head: negative offset inside headroom keeps the bytes",
	  "[xdp]")
{
	fixture f(64, 128);
	const auto original = f.buf;
	REQUIRE(bpftime_xdp_adjust_head(&f.xdp, -16) == 0);
	REQUIRE(f.len() == 144);
	REQUIRE(f.payload() == f.buf.data() + 48);
	REQUIRE(f.buf == original);
}
TEST_CASE(
	"xdp_adjust_head: negative offset before buffer_start relocates to the head",
	"[xdp]")
{
	fixture f(8, 96);
	std::vector<uint8_t> original(f.payload(), f.payload() + f.len());
	REQUIRE(bpftime_xdp_adjust_head(&f.xdp, -32) == 0);
	REQUIRE(f.xdp.data == f.xdp.buffer_start);
	REQUIRE(f.len() == 104);
	REQUIRE(std::memcmp(f.payload(), original.data(), original.size()) ==
		0);
}
TEST_CASE("xdp_adjust_head checks packet bounds", "[xdp]")
{
	fixture f(8, 60);
	REQUIRE(bpftime_xdp_adjust_head(&f.xdp, 47) == -EINVAL);
	REQUIRE(bpftime_xdp_adjust_head(&f.xdp, 46) == 0);
	REQUIRE(f.len() == 14);
	REQUIRE(bpftime_xdp_adjust_head(&f.xdp, -46) == 0);
	f.xdp.buffer_end = f.xdp.buffer_start + 32; // packet exceeds its buffer
	REQUIRE(bpftime_xdp_adjust_head(&f.xdp, -16) == -EINVAL);
}
TEST_CASE("xdp_adjust_tail clears only the newly exposed bytes", "[xdp]")
{
	fixture f(8, 64);
	const auto end = f.xdp.data_end;
	const auto before = f.buf;
	REQUIRE(bpftime_xdp_adjust_tail(&f.xdp, 65) == -EINVAL);
	REQUIRE(f.xdp.data_end == end);
	REQUIRE(bpftime_xdp_adjust_tail(&f.xdp, 0) == 0);
	REQUIRE(bpftime_xdp_adjust_tail(&f.xdp, -8) == 0);
	REQUIRE(f.xdp.data_end == end - 8);
	REQUIRE(f.buf == before);
	REQUIRE(bpftime_xdp_adjust_tail(&f.xdp, 16) == 0);
	REQUIRE(f.xdp.data_end == end + 8);
	auto expected = before;
	std::memset(expected.data() + 64, 0, 16);
	REQUIRE(f.buf == expected);
}
