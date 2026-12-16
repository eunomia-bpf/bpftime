// SPDX-License-Identifier: MIT
#include "catch2/catch_test_macros.hpp"
#include "bpftime_shm_internal.hpp"
#include "../common_def.hpp"
#include <bpf_map/shared/array_map_kernel_user.hpp>
#include <atomic>
#include <thread>
#include <vector>
#if __linux__
#include <bpf/bpf.h>
#endif

using namespace bpftime;
namespace bip = boost::interprocess;

TEST_CASE("Array backing survives fd close and reuse", "[array_lifetime]")
{
	::shm_remove remover{ std::string(get_global_shm_name()) };
	bpftime_initialize_global_shm(shm_open_type::SHM_REMOVE_AND_CREATE);
	constexpr int fd = 1201;
	const bpf_map_attr attr{
		.type = int(bpftime::bpf_map_type::BPF_MAP_TYPE_ARRAY),
		.key_size = 4,
		.value_size = 8,
		.max_ents = 2 };
	REQUIRE(bpftime_maps_create(fd, "retained", attr) == fd);
	auto &shm = shm_holder.global_shared_memory;
	{
		// Direct implementation access bypasses the public API's MPK window.
		shm_write_window_guard window(shm);
		auto retained = shm.retain_array_map(fd);
		REQUIRE(retained);
		uint32_t key = 0;
		uint64_t value = 123;
		REQUIRE(retained->elem_update(&key, &value, 0) == 0);
		bpftime_close(fd);
		REQUIRE(bpftime_maps_create(fd, "replacement", attr) == fd);
		REQUIRE(*static_cast<uint64_t *>(retained->elem_lookup(&key)) == 123);
		*static_cast<uint64_t *>(retained->elem_lookup(&key)) = 456;
		REQUIRE(*static_cast<const uint64_t *>(
				bpftime_map_lookup_elem(fd, &key)) == 0);
		retained.reset();
		bpftime_close(fd);
	}
	bpftime_destroy_global_shm();
}

using bpftime::kernel_array_lookup_scratch;

TEST_CASE("kernel array lookup scratch isolates consecutive and concurrent lookups")
{
	using pool = kernel_array_lookup_scratch;
	auto acq = [] {
		return static_cast<uint64_t *>(
			pool::acquire(sizeof(uint64_t) * 2));
	};
	void *slots[pool::slot_count];
	for (std::size_t i = 0; i < pool::slot_count; ++i) {
		slots[i] = pool::acquire(32);
		REQUIRE(slots[i] != nullptr);
		static_cast<uint8_t *>(slots[i])[0] =
			static_cast<uint8_t>(i + 1);
	}
	// Full rotation: pairwise distinct slots, later lookups never clobber.
	for (std::size_t i = 0; i < pool::slot_count; ++i)
		for (std::size_t j = 0; j < i; ++j)
			REQUIRE(slots[i] != slots[j]);
	REQUIRE(static_cast<uint8_t *>(slots[0])[0] == 1);
	REQUIRE(pool::acquire(0) == nullptr);
	REQUIRE(pool::acquire(pool::slot_capacity + 1) == nullptr);
	std::atomic<uint64_t> torn{ 0 };
	std::vector<std::thread> workers;
	for (uint32_t t = 0; t < 4; ++t)
		workers.emplace_back([&, t] {
			for (uint32_t i = 0; i < 2000; ++i) {
				auto *a = acq(), *b = acq();
				if (a == nullptr || b == nullptr || a == b) {
					torn.fetch_add(1,
						       std::memory_order_relaxed);
					continue;
				}
				const uint64_t v =
					(static_cast<uint64_t>(t + 1) << 32) ^ i;
				a[0] = a[1] = v;
				b[0] = b[1] = ~v;
				if (a[0] != v || b[0] != ~v)
					torn.fetch_add(1,
						       std::memory_order_relaxed);
			}
		});
	for (auto &th : workers)
		th.join();
	REQUIRE(torn.load() == 0);
}

#if __linux__
TEST_CASE("non-mmapable kernel array map isolates syscall fallback lookups")
{
	constexpr uint32_t num = 4, value_size = sizeof(uint64_t);
	// No BPF_F_MMAPABLE, so elem_lookup() takes the bpf_map_lookup_elem() fallback.
	int map_fd = bpf_map_create(BPF_MAP_TYPE_ARRAY, "ku_arr_fb",
				    sizeof(uint32_t), value_size, num, nullptr);
	if (map_fd < 0 &&
	    (errno == EPERM || errno == EACCES || errno == ENODEV ||
	     errno == ENOSYS))
		SKIP("privileged BPF map creation unavailable (errno="
		     << errno << ")");
	REQUIRE(map_fd >= 0);
	bpf_map_info info = {};
	uint32_t info_len = sizeof(info);
	REQUIRE(bpf_obj_get_info_by_fd(map_fd, &info, &info_len) == 0);
	const std::string shm_name =
		"_KERNEL_ARRAY_FB-" + std::to_string(getpid());
	::shm_remove remover{ shm_name };
	bip::managed_shared_memory mem(bip::create_only, shm_name.c_str(),
				       4 << 20);
	bpftime::array_map_kernel_user_impl map(mem, info.id, value_size, num);
	for (uint32_t k = 0; k < num; ++k) {
		uint64_t val = 0x1000000000000001ULL * (k + 1u);
		REQUIRE(bpf_map_update_elem(map_fd, &k, &val, BPF_ANY) == 0);
	}
	uint32_t k0 = 0, k1 = 1;
	auto *p0 = static_cast<uint64_t *>(map.elem_lookup(&k0));
	auto *p1 = static_cast<uint64_t *>(map.elem_lookup(&k1));
	REQUIRE(p0 != nullptr);
	REQUIRE(p1 != nullptr);
	REQUIRE(p0 != p1);
	REQUIRE(*p0 == 0x1000000000000001ULL);
	REQUIRE(*p1 == 0x2000000000000002ULL);
	close(map_fd);
}
#endif
