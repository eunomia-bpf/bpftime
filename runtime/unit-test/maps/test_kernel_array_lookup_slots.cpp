/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <boost/interprocess/exceptions.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <catch2/catch_test_macros.hpp>
#include <unit-test/common_def.hpp>
#include <atomic>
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
#include <cerrno>
#include <unistd.h>
#endif

using bpftime::kernel_array_lookup_slots;

TEST_CASE("kernel array lookup slots isolate consecutive and concurrent lookups")
{
	constexpr std::size_t value_size = 32;
	std::vector<void *> ptrs;
	for (std::size_t i = 0; i < kernel_array_lookup_slots::slot_count; ++i) {
		void *p = kernel_array_lookup_slots::acquire(value_size);
		REQUIRE(p != nullptr);
		std::memset(p, static_cast<int>(0x20 + i), value_size);
		ptrs.push_back(p);
	}

	std::set<void *> unique_ptrs(ptrs.begin(), ptrs.end());
	REQUIRE(unique_ptrs.size() == kernel_array_lookup_slots::slot_count);
	for (std::size_t i = 0; i < ptrs.size(); ++i) {
		const auto *bytes = static_cast<const uint8_t *>(ptrs[i]);
		for (std::size_t b = 0; b < value_size; ++b)
			REQUIRE(bytes[b] == static_cast<uint8_t>(0x20 + i));
	}

	REQUIRE(kernel_array_lookup_slots::acquire(0) == nullptr);
	REQUIRE(kernel_array_lookup_slots::acquire(
			kernel_array_lookup_slots::slot_capacity + 1) ==
		nullptr);

	std::atomic<uint64_t> torn_reads{ 0 };
	std::vector<std::thread> workers;
	for (uint32_t tid = 0; tid < 4; ++tid) {
		workers.emplace_back([tid, &torn_reads] {
			for (uint32_t iter = 0; iter < 4000; ++iter) {
				auto *a = static_cast<uint64_t *>(
					kernel_array_lookup_slots::acquire(
						sizeof(uint64_t) * 2));
				auto *b = static_cast<uint64_t *>(
					kernel_array_lookup_slots::acquire(
						sizeof(uint64_t) * 2));
				if (a == nullptr || b == nullptr || a == b) {
					torn_reads.fetch_add(
						1, std::memory_order_relaxed);
					continue;
				}
				const uint64_t va =
					(static_cast<uint64_t>(tid + 1) << 32) ^
					iter;
				const uint64_t vb = ~va;
				a[0] = va;
				a[1] = va;
				b[0] = vb;
				b[1] = vb;
				if (a[0] != va || a[1] != va || b[0] != vb ||
				    b[1] != vb) {
					torn_reads.fetch_add(
						1, std::memory_order_relaxed);
				}
			}
		});
	}
	for (auto &t : workers)
		t.join();
	REQUIRE(torn_reads.load() == 0);
}

#if __linux__
TEST_CASE("non-mmapable kernel array map isolates syscall fallback lookups")
{
	constexpr uint32_t value_size = sizeof(uint64_t);
	constexpr uint32_t num_entries = 4;
	const std::string shm_name =
		"_KERNEL_ARRAY_FALLBACK_SLOT_TEST-" + std::to_string(getpid());

	// Omit BPF_F_MMAPABLE so init_map_fd() leaves mmap_ptr == nullptr and
	// elem_lookup() exercises the bpf_map_lookup_elem() syscall path.
	int map_fd = bpf_map_create(BPF_MAP_TYPE_ARRAY, "ku_arr_fb",
				    sizeof(uint32_t), value_size, num_entries,
				    nullptr);
	if (map_fd < 0 &&
	    (errno == EPERM || errno == EACCES || errno == ENODEV ||
	     errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable in sandbox (errno="
		     << errno << ")");
	REQUIRE(map_fd >= 0);

	struct bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	if (bpf_obj_get_info_by_fd(map_fd, &info, &info_len) != 0) {
		close(map_fd);
		FAIL("bpf_obj_get_info_by_fd failed");
	}

	std::unique_ptr<boost::interprocess::managed_shared_memory> mem_holder;
	try {
		shm_remove remover{ std::string(shm_name) };
		mem_holder = std::make_unique<
			boost::interprocess::managed_shared_memory>(
			boost::interprocess::create_only, shm_name.c_str(),
			4 << 20);

		bpftime::array_map_kernel_user_impl map(
			*mem_holder, info.id, value_size, num_entries);

		for (uint32_t k = 0; k < num_entries; ++k) {
			uint64_t val = 0x1000000000000001ULL * (k + 1u);
			REQUIRE(bpf_map_update_elem(map_fd, &k, &val,
						    BPF_ANY) == 0);
		}

		uint32_t k0 = 0, k1 = 1;
		auto *p0 = static_cast<uint64_t *>(map.elem_lookup(&k0));
		auto *p1 = static_cast<uint64_t *>(map.elem_lookup(&k1));
		REQUIRE(p0 != nullptr);
		REQUIRE(p1 != nullptr);
		REQUIRE(p0 != p1);
		REQUIRE(*p0 == 0x1000000000000001ULL);
		REQUIRE(*p1 == 0x2000000000000002ULL);

		std::atomic<uint64_t> mismatches{ 0 };
		std::vector<std::thread> readers;
		for (uint32_t t = 0; t < 4; ++t) {
			readers.emplace_back([&map, t, &mismatches] {
				for (uint32_t iter = 0; iter < 500; ++iter) {
					uint32_t k = (t + iter) % num_entries;
					uint64_t expected =
						0x1000000000000001ULL *
						(k + 1u);
					auto *got = static_cast<uint64_t *>(
						map.elem_lookup(&k));
					if (got == nullptr ||
					    *got != expected) {
						mismatches.fetch_add(
							1,
							std::memory_order_relaxed);
					}
				}
			});
		}
		for (auto &th : readers)
			th.join();
		REQUIRE(mismatches.load() == 0);
	} catch (const boost::interprocess::interprocess_exception &e) {
		close(map_fd);
		const int ec = e.get_native_error();
		if (ec == EACCES || ec == ENOSPC)
			SKIP("sandbox rejects shared-memory creation: "
			     << e.what());
		throw;
	}
	close(map_fd);
}
#endif
