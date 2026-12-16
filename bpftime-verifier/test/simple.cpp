#include <catch2/catch_message.hpp>
#include <cstdint>
#include <iostream>
#include <ostream>
#include <catch2/catch_test_macros.hpp>
#include "linux/bpf.h"
#include <catch2/matchers/catch_matchers_string.hpp>
#include <iterator>
#include <map>
#include <vector>
#include <bpftime-verifier.hpp>
using namespace bpftime;
using namespace verifier;
/*
a * b / 2 for 32 bit
clang -Xlinker --export-dynamic -O2 -target bpf -m32 -c example/bpf/mul.bpf.c -o prog.o
*/
static const unsigned char bpf_mul_optimized[] = { 0xb7, 0x00, 0x00, 0x00,
						   0x02, 0x00, 0x00, 0x00,
						   0x95, 0x00, 0x00, 0x00,
						   0x00, 0x00, 0x00, 0x00 };
static const uint64_t bad_ebpf_program[] = { 0xaabbccddeeff1122,
					     0x1122334455667788 };
TEST_CASE("Test verify simple ebpf programs", "[simple]")
{
	SECTION("verify correct programs")
	{
		auto ret = verify_ebpf_program(
			(uint64_t *)(uintptr_t)(&bpf_mul_optimized),
			sizeof(bpf_mul_optimized) / 8, "uprobe/read");
		REQUIRE_FALSE(ret.has_value());
	}
	SECTION("varify bad programs")
	{
		auto ret = verify_ebpf_program(bad_ebpf_program,
					       sizeof(bad_ebpf_program),
					       "uprobe/read");
		INFO(ret.value());
		REQUIRE(ret.has_value());
	}
}

using Catch::Matchers::ContainsSubstring;

// libbpf loads kprobe, uprobe, uretprobe and USDT programs (and bpftime's
// GPU kprobes) as BPF_PROG_TYPE_KPROBE; the syscall server verifies them
// under the "kprobe/" section, whose context is pt_regs.
static constexpr uint64_t insn(uint8_t op, uint8_t dst, uint8_t src,
			       int16_t off, int32_t imm)
{
	return (uint64_t)op | ((uint64_t)(dst | (src << 4)) << 8) |
	       ((uint64_t)(uint16_t)off << 16) | ((uint64_t)(uint32_t)imm << 32);
}

static constexpr uint64_t exit_insn = insn(0x95, 0, 0, 0, 0);
static constexpr uint64_t r0_zero = insn(0xb7, 0, 0, 0, 0);

static const char *kprobe_section = "kprobe/";

TEST_CASE("kprobe programs reading pt_regs pass", "[kprobe]")
{
	set_available_helpers({});
	set_map_descriptors({});
	// r0 = *(u64 *)(r1 + 8); r0 = 0; exit
	const uint64_t prog[] = { insn(0x79, 0, 1, 8, 0), r0_zero, exit_insn };
	auto ret = verify_ebpf_program(prog, std::size(prog), kprobe_section);
	INFO(ret.value_or(""));
	REQUIRE_FALSE(ret.has_value());
}

TEST_CASE("kprobe programs dereferencing a constant address are rejected",
	  "[kprobe]")
{
	set_available_helpers({});
	set_map_descriptors({});
	// r1 = 0xdeadbeef ll; r0 = *(u64 *)(r1 + 0); exit
	const uint64_t prog[] = { insn(0x18, 1, 0, 0, (int32_t)0xdeadbeef),
				  insn(0, 0, 0, 0, 0), insn(0x79, 0, 1, 0, 0),
				  exit_insn };
	auto ret = verify_ebpf_program(prog, std::size(prog), kprobe_section);
	REQUIRE(ret.has_value());
	REQUIRE_THAT(ret.value(),
		     ContainsSubstring("Only pointers can be dereferenced"));
}

TEST_CASE("kprobe programs reading past pt_regs are rejected", "[kprobe]")
{
	set_available_helpers({});
	set_map_descriptors({});
	// r0 = *(u64 *)(r1 + 4096); exit
	const uint64_t prog[] = { insn(0x79, 0, 1, 4096, 0), exit_insn };
	auto ret = verify_ebpf_program(prog, std::size(prog), kprobe_section);
	REQUIRE(ret.has_value());
	REQUIRE_THAT(ret.value(),
		     ContainsSubstring("Upper bound must be at most"));
}

TEST_CASE("kprobe programs dividing by zero are rejected", "[kprobe]")
{
	set_available_helpers({});
	set_map_descriptors({});
	// r0 = 1; r1 = 0; r0 /= r1; exit
	const uint64_t prog[] = { insn(0xb7, 0, 0, 0, 1),
				  insn(0xb7, 1, 0, 0, 0),
				  insn(0x3f, 0, 1, 0, 0), exit_insn };
	auto ret = verify_ebpf_program(prog, std::size(prog), kprobe_section);
	REQUIRE(ret.has_value());
	REQUIRE_THAT(ret.value(),
		     ContainsSubstring("Possible division by zero"));
}

TEST_CASE("verifier platform limits are reported instead of thrown",
	  "[kprobe]")
{
	// bpf_map_lookup_elem on a map type the platform does not describe.
	set_available_helpers(std::vector<int32_t>{ 1 });
	set_map_descriptors(std::map<int, BpftimeMapDescriptor>{
		{ 7, BpftimeMapDescriptor{ .original_fd = 7,
					   .type = BPF_MAP_TYPE_PERCPU_ARRAY,
					   .key_size = 4,
					   .value_size = 8,
					   .max_entries = 1,
					   .inner_map_fd = 0 } } });
	// *(u32 *)(r10 - 4) = 0 via r1; r2 = r10 - 4; r1 = map_by_fd(7);
	// call 1; r0 = 0; exit
	const uint64_t prog[] = { insn(0xb7, 1, 0, 0, 0),
				  insn(0x63, 10, 1, -4, 0),
				  insn(0xbf, 2, 10, 0, 0),
				  insn(0x07, 2, 0, 0, -4),
				  insn(0x18, 1, 1, 0, 7),
				  insn(0, 0, 0, 0, 0),
				  insn(0x85, 0, 0, 0, 1),
				  r0_zero,
				  exit_insn };
	std::optional<std::string> ret;
	REQUIRE_NOTHROW(ret = verify_ebpf_program(prog, std::size(prog),
						  kprobe_section));
	REQUIRE(ret.has_value());
	REQUIRE_THAT(ret.value(),
		     ContainsSubstring("Unsupported map type"));
}
