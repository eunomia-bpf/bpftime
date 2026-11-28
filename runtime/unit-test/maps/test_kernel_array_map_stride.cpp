// Regression tests for the stride used when addressing a kernel
// BPF_F_MMAPABLE array map through its mmap'ed region.
//
// The kernel lays out such arrays with elem_size = round_up(value_size, 8)
// (kernel/bpf/arraymap.c); the userspace mapping must index elements with
// the same stride. The old code addressed the mmap region with
// key * value_size, which for a 4-byte value and key >= 1 reads the
// previous element's padding instead of the requested element.
//
// A real kernel map cannot be created in an unprivileged unit test, so the
// layout test reproduces the kernel's byte-exact mmap layout in a local
// buffer and drives the same production stride primitive that every mmap
// access site now calls.

#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <cstring>
#include <vector>

TEST_CASE("kernel mmapable array map element stride rounds up to eight bytes")
{
	REQUIRE(bpftime::kernel_array_map_elem_stride(1) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(4) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(7) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(8) == 8);
	REQUIRE(bpftime::kernel_array_map_elem_stride(9) == 16);
	REQUIRE(bpftime::kernel_array_map_elem_stride(12) == 16);
	REQUIRE(bpftime::kernel_array_map_elem_stride(16) == 16);
	REQUIRE(bpftime::kernel_array_map_elem_stride(20) == 24);
}

TEST_CASE("kernel array mmap layout needs the stride for four-byte values")
{
	constexpr uint32_t value_size = 4;
	constexpr uint32_t num_entries = 8;
	const size_t stride = bpftime::kernel_array_map_elem_stride(value_size);
	REQUIRE(stride == 8);

	// Model the kernel mmap region: each element occupies an 8-byte slot,
	// its upper (stride - value_size) bytes are kernel padding.
	std::vector<uint8_t> region(stride * num_entries, 0);
	for (uint32_t k = 0; k < num_entries; ++k) {
		uint32_t pattern = 0x01010101u * (k + 1u);
		std::memcpy(region.data() + k * stride, &pattern, value_size);
	}

	for (uint32_t k = 0; k < num_entries; ++k) {
		uint32_t observed = 0;
		std::memcpy(
			&observed,
			region.data() +
				k * bpftime::kernel_array_map_elem_stride(
					value_size),
			value_size);
		REQUIRE(observed == 0x01010101u * (k + 1u));

		// The previous key * value_size formula addresses the wrong
		// window for every key >= 1, which is the reported defect.
		uint32_t bare_formula = 0;
		std::memcpy(&bare_formula,
			    region.data() + k * value_size, value_size);
		if (k >= 1)
			REQUIRE(bare_formula != observed);
	}
}

TEST_CASE("kernel array mmap layout needs the stride for twelve-byte values")
{
	constexpr uint32_t value_size = 12;
	constexpr uint32_t num_entries = 4;
	const size_t stride = bpftime::kernel_array_map_elem_stride(value_size);
	REQUIRE(stride == 16);

	std::vector<uint8_t> region(stride * num_entries, 0);
	for (uint32_t k = 0; k < num_entries; ++k) {
		std::vector<uint8_t> pattern(value_size,
					     static_cast<uint8_t>(k + 1));
		std::memcpy(region.data() + k * stride, pattern.data(),
			    value_size);
	}

	for (uint32_t k = 0; k < num_entries; ++k) {
		const uint8_t *slot =
			region.data() +
			k * bpftime::kernel_array_map_elem_stride(value_size);
		for (uint32_t b = 0; b < value_size; ++b)
			REQUIRE(slot[b] == static_cast<uint8_t>(k + 1));
	}
}
