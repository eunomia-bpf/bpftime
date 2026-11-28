// Regression tests for the stride used when addressing a kernel
// BPF_F_MMAPABLE array map through its mmap'ed region.
//
// The kernel lays out such arrays with elem_size = round_up(value_size, 8)
// (kernel/bpf/arraymap.c); the userspace mapping must index elements with
// the same stride. The old code addressed the mmap region with
// key * value_size, which for a 4-byte value and key >= 1 reads the
// previous element's padding instead of the requested element.
//
// Coverage:
//   1. a direct arithmetic check of the production stride primitive used by
//      every mmap access site (no privileges, no simulated kernel);
//   2. a real BPF_F_MMAPABLE kernel array map driven through the production
//      array_map_kernel_user_impl mmap accessors in both directions, which
//      fails on master for every key >= 1. Only resource acquisition can
//      skip; production assertions always fail hard.

#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <catch2/catch_test_macros.hpp>
#include <unit-test/common_def.hpp>
#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>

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

#if __linux__
// Real failure mode: a privileged BPF_F_MMAPABLE array map with four-byte
// values, driven through the production mmap accessors. On master the
// key * value_size addressing makes every key >= 1 read or write the wrong
// slot, so the round-trip assertions below fail there.
TEST_CASE("kernel mmapable array map round-trips four-byte values by stride")
{
	constexpr uint32_t value_size = sizeof(uint32_t);
	constexpr uint32_t num_entries = 8;
	// Pid suffix rules out cross-run/cross-build EEXIST: every process gets
	// a unique segment name, so create_only can only fail on a genuine
	// environment error (EACCES/ENOSPC), never on a stale leftover.
	const std::string shm_name =
		"_KERNEL_ARRAY_STRIDE_REAL_MAP_TEST-" +
		std::to_string(getpid());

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

	// Only the segment creation is allowed to skip, and only for real
	// resource errors. Everything below is production behavior and must
	// fail the test rather than be hidden by a skip.
	std::unique_ptr<boost::interprocess::managed_shared_memory> mem_holder;
	try {
		// Brace initialization is required: parentheses here parse as
		// a function declaration (most vexing parse), which would
		// create no remover and leak the 20 MiB segment every run.
		shm_remove remover{ std::string(shm_name) };
		mem_holder =
			std::make_unique<boost::interprocess::managed_shared_memory>(
				boost::interprocess::create_only,
				shm_name.c_str(), 20 << 20);
	} catch (const boost::interprocess::interprocess_exception &e) {
		const int ec = e.get_native_error();
		if (ec == EACCES || ec == ENOSPC)
			SKIP("sandbox rejects shared-memory creation: "
			     << e.what());
		throw; // any other error (e.g. EEXIST bug) must fail
	}
	auto &mem = *mem_holder;

	// km_id > 0 selects the kernel-backed, mmap'ed implementation.
	// Scope the map inside its own block so its destructor (and any
	// segment-manager-backed members it owns) runs to completion before
	// the shared-memory segment below is deleted. Destroying the segment
	// first would let a later destructor touch unmapped memory.
	{
		bpftime::array_map_kernel_user_impl map(
			mem, info.id, value_size, num_entries);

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
	} // map destructor runs here, before the segment is deleted.

	// mem_holder destructor runs here, after the map's inner block;
	// the remover's destructor then unlinks the segment name.
	close(map_fd);
}
#endif
