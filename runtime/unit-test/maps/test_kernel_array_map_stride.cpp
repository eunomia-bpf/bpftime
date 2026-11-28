// Regression tests for the stride used when addressing a kernel
// BPF_F_MMAPABLE array map through its mmap'ed region.
//
// The kernel lays out such arrays with elem_size = round_up(value_size, 8)
// (kernel/bpf/arraymap.c); the userspace mapping must index elements with
// the same stride. The old code addressed the mmap region with
// key * value_size, which for a 4-byte value and key >= 1 reads the
// previous element's padding instead of the requested element.
//
// Two layers are covered:
//   1. pure arithmetic / local-layout checks (no privileges needed);
//   2. a real BPF_F_MMAPABLE kernel array map driven through the production
//      array_map_kernel_user_impl mmap accessors, which fails on master for
//      every key >= 1. The kernel case is skipped, not faked, when the
//      sandbox cannot create or wire the privileged resources.

#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <catch2/catch_test_macros.hpp>
#include <unit-test/common_def.hpp>
#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cstdint>
#include <cstring>
#include <system_error>
#include <vector>

#if __linux__
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <errno.h>
#include <unistd.h>
#endif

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

#if __linux__
// Real failure mode: a privileged BPF_F_MMAPABLE array map with four-byte
// values, driven through the production mmap accessors. On master the
// key * value_size addressing makes every key >= 1 read or write the wrong
// slot, so the round-trip assertions below fail there.
TEST_CASE("kernel mmapable array map round-trips four-byte values by stride")
{
	constexpr uint32_t value_size = sizeof(uint32_t);
	constexpr uint32_t num_entries = 8;
	const char *shm_name = "_KERNEL_ARRAY_STRIDE_REAL_MAP_TEST";

	LIBBPF_OPTS(bpf_map_create_opts, create_opts);
	create_opts.map_flags = BPF_F_MMAPABLE;
	int map_fd = bpf_map_create(BPF_MAP_TYPE_ARRAY, "stride_array",
				    sizeof(uint32_t), value_size,
				    num_entries, &create_opts);
	if (map_fd < 0 &&
	    (errno == EPERM || errno == EACCES || errno == ENODEV ||
	     errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable in sandbox "
		     "(errno="
		     << errno << ")");
	REQUIRE(map_fd >= 0);

	struct bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	REQUIRE(bpf_obj_get_info_by_fd(map_fd, &info, &info_len) == 0);
	REQUIRE(info.type == BPF_MAP_TYPE_ARRAY);
	REQUIRE(info.value_size == value_size);
	REQUIRE(info.max_entries == num_entries);

	// Restricted sandboxes (e.g. the MPK build) can allow bpf_map_create
	// but reject the shared-memory segment or the fixed mmap wiring the
	// kernel-backed implementation needs. Those are environment setup
	// failures, not stride regressions: skip with the platform message.
	// Catch2's own assertion exception is neither of the two types caught
	// below, so every value mismatch still fails the test hard.
	try {
		shm_remove remover(std::string(shm_name));
		boost::interprocess::managed_shared_memory mem(
			boost::interprocess::create_only, shm_name,
			20 << 20);

		// km_id > 0 selects the kernel-backed, mmap'ed implementation.
		bpftime::array_map_kernel_user_impl map(mem, info.id,
							 value_size,
							 num_entries);

		// Direction 1: kernel writes each key, the mmap accessor must
		// read back the value belonging to that key (master fails for
		// key >= 1).
		for (uint32_t k = 0; k < num_entries; ++k) {
			uint32_t value = 0x9E3779B1u * (k + 1u);
			REQUIRE(bpf_map_update_elem(map_fd, &k, &value,
						    BPF_ANY) == 0);
		}
		for (uint32_t k = 0; k < num_entries; ++k) {
			void *ptr = map.elem_lookup(&k);
			REQUIRE(ptr != nullptr);
			REQUIRE(*static_cast<uint32_t *>(ptr) ==
				0x9E3779B1u * (k + 1u));
		}

		// Direction 2: the mmap accessor writes by stride, the kernel
		// must observe each key independently (master corrupts
		// neighbouring slots for key >= 1).
		for (uint32_t k = 0; k < num_entries; ++k) {
			uint32_t value = 0x85EBCA77u ^ (k * 0x01010101u);
			REQUIRE(map.elem_update(&k, &value, BPF_ANY) == 0);
		}
		for (uint32_t k = 0; k < num_entries; ++k) {
			uint32_t value = 0;
			REQUIRE(bpf_map_lookup_elem(map_fd, &k, &value) == 0);
			REQUIRE(value ==
				(0x85EBCA77u ^ (k * 0x01010101u)));
		}

		// Direction 3: the mmap delete path zeroes the targeted slot
		// only.
		uint32_t target = num_entries / 2;
		REQUIRE(map.elem_delete(&target) == 0);
		uint32_t zeroed = 0xFFFFFFFFu;
		REQUIRE(bpf_map_lookup_elem(map_fd, &target, &zeroed) == 0);
		REQUIRE(zeroed == 0);
		uint32_t neighbour = 0;
		uint32_t neighbour_key = target + 1;
		REQUIRE(bpf_map_lookup_elem(map_fd, &neighbour_key,
					   &neighbour) == 0);
		REQUIRE(neighbour ==
			(0x85EBCA77u ^
			 (neighbour_key * 0x01010101u)));
	} catch (const boost::interprocess::interprocess_exception &e) {
		SKIP("sandbox rejects the mmap/SHM setup: " << e.what());
	} catch (const std::system_error &e) {
		SKIP("sandbox rejects the mmap/SHM setup: " << e.what());
	}

	close(map_fd);
}
#endif
