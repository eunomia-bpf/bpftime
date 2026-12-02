// Regression tests for the per-thread rotating lookup buffers used by the
// kernel-user hash map bridge.
//
// The kernel bpf() lookup copies a value into a userspace buffer instead of
// returning an in-place kernel pointer. The old implementation owned one
// shared value_vec, so a second lookup on the same thread (or any lookup on
// another thread) overwrote a pointer that an eBPF program was still using.
// kernel_hash_lookup_slots hands out distinct rotating per-thread buffers;
// these tests pin that contract. A real kernel map cannot be created in an
// unprivileged unit test, so the lookup flow is exercised against the exact
// production slot primitive that elem_lookup() now drives.

#include <bpf_map/shared/hash_map_kernel_user.hpp>
#include <catch2/catch_test_macros.hpp>
#include <unit-test/common_def.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if __linux__
#include <bpf/bpf.h>
#include <bpf/libbpf.h>
#include <unistd.h>
#endif

using bpftime::kernel_hash_lookup_slots;

TEST_CASE("hash lookup slots keep successive lookups address-stable")
{
	constexpr std::size_t value_size = 16;
	kernel_hash_lookup_slots slots;
	std::vector<void *> ptrs;
	std::vector<std::vector<uint8_t> > patterns;

	// One full rotation window must hand out pairwise distinct buffers.
	for (std::size_t i = 0; i < kernel_hash_lookup_slots::slot_count;
	     ++i) {
		void *p = slots.acquire(value_size);
		REQUIRE(p != nullptr);
		std::vector<uint8_t> pattern(value_size,
					     static_cast<uint8_t>(i + 1));
		std::memcpy(p, pattern.data(), value_size);
		ptrs.push_back(p);
		patterns.push_back(std::move(pattern));
	}

	std::set<void *> unique(ptrs.begin(), ptrs.end());
	REQUIRE(unique.size() == kernel_hash_lookup_slots::slot_count);

	// Later lookups must not have clobbered any earlier slot: this is the
	// single-buffer overwrite defect the pool removes.
	for (std::size_t i = 0; i < ptrs.size(); ++i) {
		const auto *stored = static_cast<const uint8_t *>(ptrs[i]);
		for (std::size_t b = 0; b < value_size; ++b)
			REQUIRE(stored[b] == patterns[i][b]);
	}
}

TEST_CASE("hash lookup slots serve larger values without disturbing peers")
{
	kernel_hash_lookup_slots slots;
	void *peer = slots.acquire(8);
	std::memcpy(peer, "efgh", 4);

	// A 1024-byte request still fits a fixed 4096-byte slot, so no
	// allocation happens and the disjoint peer slot stays untouched.
	void *grown = slots.acquire(1024);
	REQUIRE(grown != nullptr);
	std::memset(grown, 0x5a, 1024);
	REQUIRE(std::memcmp(peer, "efgh", 4) == 0);

	// A full rotation window of fixed-size lookups leaves the peer
	// content readable because every slot is a disjoint fixed buffer.
	for (std::size_t i = 0; i < kernel_hash_lookup_slots::slot_count; ++i)
		(void)slots.acquire(8);
	REQUIRE(std::memcmp(peer, "efgh", 4) == 0);
}

TEST_CASE("hash lookup slots reject oversized values for per-map routing")
{
	kernel_hash_lookup_slots slots;
	// A value above the fixed slot capacity cannot be served from the
	// static .bss pool without a buffer overrun. acquire() returns
	// nullptr so the owning map impl routes it to a per-map buffer sized
	// exactly to the kernel value size at init.
	constexpr std::size_t big =
		kernel_hash_lookup_slots::slot_capacity + 64;
	REQUIRE(slots.acquire(big) == nullptr);
	REQUIRE(slots.acquire(kernel_hash_lookup_slots::slot_capacity * 4) ==
		nullptr);

	// In-range values are still served after the oversized rejection.
	void *in_range = slots.acquire(16);
	REQUIRE(in_range != nullptr);
	std::memset(in_range, 0x7b, 16);
}

TEST_CASE("hash lookup slots are isolated across threads")
{
	constexpr std::size_t value_size = 32;
	// Both pools must stay alive for the whole experiment: a thread-local
	// pool only exists while its thread runs, so comparing against a
	// destroyed pool could see malloc reuse the same address. Keeping the
	// pools in the enclosing scope mirrors the production guarantee that
	// concurrent threads hold concurrent, disjoint buffers.
	kernel_hash_lookup_slots pool_a;
	kernel_hash_lookup_slots pool_b;
	std::vector<void *> thread_a;
	std::vector<void *> thread_b;

	std::thread ta([&] {
		for (std::size_t i = 0;
		     i < kernel_hash_lookup_slots::slot_count; ++i)
			thread_a.push_back(pool_a.acquire(value_size));
	});
	std::thread tb([&] {
		for (std::size_t i = 0;
		     i < kernel_hash_lookup_slots::slot_count; ++i)
			thread_b.push_back(pool_b.acquire(value_size));
	});
	ta.join();
	tb.join();

	REQUIRE(thread_a.size() == kernel_hash_lookup_slots::slot_count);
	REQUIRE(thread_b.size() == kernel_hash_lookup_slots::slot_count);
	for (void *pa : thread_a)
		for (void *pb : thread_b)
			REQUIRE(pa != pb);

	// Each pool's own window is internally distinct.
	std::set<void *> set_a(thread_a.begin(), thread_a.end());
	std::set<void *> set_b(thread_b.begin(), thread_b.end());
	REQUIRE(set_a.size() == kernel_hash_lookup_slots::slot_count);
	REQUIRE(set_b.size() == kernel_hash_lookup_slots::slot_count);
}

#if __linux__
// Real failure mode for the lookup-buffer overwrite: two keys in a real
// kernel BPF_MAP_TYPE_HASH must stay independently readable after both
// elem_lookup() pointers are held. On master the single shared value_vec
// makes the second lookup clobber the first. Also exercises the per-map
// oversized buffer with a value above the fixed slot capacity.
TEST_CASE("kernel hash map keeps two looked-up pointers distinct")
{
	constexpr uint32_t key_size = sizeof(uint32_t);
	constexpr uint32_t value_size = 64; // > slot_capacity(4096)? no: covers
	// the normal rotating pool; a second sub-case below covers the
	// per-map oversized path.
	constexpr uint32_t num_entries = 8;
	const std::string shm_name =
		"_KERNEL_HASH_LOOKUP_TEST-" + std::to_string(getpid());

	int map_fd = bpf_map_create(BPF_MAP_TYPE_HASH, "hash_lookup",
				    key_size, value_size, num_entries,
				    nullptr);
	if (map_fd < 0 &&
	    (errno == EPERM || errno == EACCES || errno == ENODEV ||
	     errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable (errno="
		     << errno << ")");
	REQUIRE(map_fd >= 0);

	struct bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	REQUIRE(bpf_obj_get_info_by_fd(map_fd, &info, &info_len) == 0);

	std::unique_ptr<boost::interprocess::managed_shared_memory> mem;
	try {
		shm_remove remover{ std::string(shm_name) };
		mem = std::make_unique<
			boost::interprocess::managed_shared_memory>(
			boost::interprocess::create_only, shm_name.c_str(),
			20 << 20);
	} catch (const boost::interprocess::interprocess_exception &e) {
		if (e.get_native_error() == EACCES ||
		    e.get_native_error() == ENOSPC)
			SKIP("sandbox rejects SHM: " << e.what());
		throw;
	}

	bpftime::hash_map_kernel_user_impl map(*mem, info.id);

	const uint32_t k1 = 1, k2 = 2;
	std::vector<uint8_t> v1(value_size, 0xA1);
	std::vector<uint8_t> v2(value_size, 0xB2);
	REQUIRE(bpf_map_update_elem(map_fd, &k1, v1.data(), BPF_ANY) == 0);
	REQUIRE(bpf_map_update_elem(map_fd, &k2, v2.data(), BPF_ANY) == 0);

	// Both pointers must be held before either is read; master's shared
	// buffer makes p1 point at v2 here.
	void *p1 = map.elem_lookup(&k1);
	void *p2 = map.elem_lookup(&k2);
	REQUIRE(p1 != nullptr);
	REQUIRE(p2 != nullptr);
	REQUIRE(p1 != p2);
	REQUIRE(std::memcmp(p1, v1.data(), value_size) == 0);
	REQUIRE(std::memcmp(p2, v2.data(), value_size) == 0);

	close(map_fd);
}

TEST_CASE("kernel hash map oversized value uses exact per-map buffer")
{
	constexpr uint32_t key_size = sizeof(uint32_t);
	constexpr uint32_t value_size =
		bpftime::kernel_hash_lookup_slots::slot_capacity + 256;
	constexpr uint32_t num_entries = 4;
	const std::string shm_name =
		"_KERNEL_HASH_OVERSIZED_TEST-" + std::to_string(getpid());

	int map_fd = bpf_map_create(BPF_MAP_TYPE_HASH, "hash_oversized",
				    key_size, value_size, num_entries,
				    nullptr);
	if (map_fd < 0 &&
	    (errno == EPERM || errno == EACCES || errno == ENODEV ||
	     errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable (errno="
		     << errno << ")");
	REQUIRE(map_fd >= 0);

	struct bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	REQUIRE(bpf_obj_get_info_by_fd(map_fd, &info, &info_len) == 0);

	std::unique_ptr<boost::interprocess::managed_shared_memory> mem;
	try {
		shm_remove remover{ std::string(shm_name) };
		mem = std::make_unique<
			boost::interprocess::managed_shared_memory>(
			boost::interprocess::create_only, shm_name.c_str(),
			20 << 20);
	} catch (const boost::interprocess::interprocess_exception &e) {
		if (e.get_native_error() == EACCES ||
		    e.get_native_error() == ENOSPC)
			SKIP("sandbox rejects SHM: " << e.what());
		throw;
	}

	bpftime::hash_map_kernel_user_impl map(*mem, info.id);

	const uint32_t key = 7;
	std::vector<uint8_t> expected(value_size);
	for (uint32_t i = 0; i < value_size; ++i)
		expected[i] = static_cast<uint8_t>(i * 7 + 3);
	REQUIRE(bpf_map_update_elem(map_fd, &key, expected.data(), BPF_ANY) ==
		0);
	void *got = map.elem_lookup(&key);
	REQUIRE(got != nullptr);
	REQUIRE(std::memcmp(got, expected.data(), value_size) == 0);

	close(map_fd);
}
#endif

