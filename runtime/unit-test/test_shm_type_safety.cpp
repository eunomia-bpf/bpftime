/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "unit-test/common_def.hpp"
#include "bpftime_shm.hpp"
#if defined(__linux__) && defined(BPFTIME_BUILD_WITH_LIBBPF)
#include "bpf_map/shared/kernel_user_map.hpp"
#include "bpf_map/shared/perf_event_array_kernel_user.hpp"
#endif
#include <bpftime_runtime_rs.h>
#include <handler/map_handler.hpp>
#include "robust_shm_mutex.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_shm_safe.hpp"
#include "handler/handler_manager.hpp"
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include "bpf_attach_ctx.hpp"
#endif
#include <catch2/catch_test_macros.hpp>
#include <barrier>
#include <cerrno>
#include <fcntl.h>
#include <future>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <variant>
#include <vector>

using namespace bpftime;

namespace
{

struct pod_shm_entry {
	uint32_t a;
	uint64_t b;
	char tag[16];
};

struct polymorphic_shm_bad {
	int x = 0;
	virtual ~polymorphic_shm_bad() = default;
};

struct pointer_member_bad {
	uint32_t len;
	void *host_addr;
};

struct ref_member_bad {
	const int &host_ref;
};

struct nested_stl_bad {
	int id;
	struct inner {
		std::vector<int> heap_vec;
	} sub;
};

static_assert(shm_safe_type<int>);
static_assert(shm_safe_type<shm_map_slot>);
#if defined(__linux__) && defined(BPFTIME_BUILD_WITH_LIBBPF)
static_assert(shm_safe_type<kernel_user_map_impl>);
static_assert(shm_safe_type<perf_event_array_kernel_user_impl>);
#endif
static_assert(shm_safe_type<pod_shm_entry>);
static_assert(shm_safe_type<uint64_t[8]>);
static_assert(shm_safe_type<std::optional<pod_shm_entry>>);
static_assert(shm_safe_type<std::pair<uint32_t, uint64_t>>);
static_assert(shm_safe_type<std::tuple<int, uint32_t, pod_shm_entry>>);
static_assert(shm_safe_type<std::variant<std::monostate, pod_shm_entry>>);
static_assert(shm_safe_type<handler_variant>);
static_assert(shm_safe_type<handler_manager>);

static_assert(!shm_safe_type<void *>);
static_assert(!shm_safe_type<const char *>);
static_assert(!shm_safe_type<int &>);
static_assert(!shm_safe_type<shm_init_ctx>);
static_assert(!shm_safe_type<polymorphic_shm_bad>);
static_assert(!shm_safe_type<pointer_member_bad>);
static_assert(!shm_safe_type<ref_member_bad>);
static_assert(!shm_safe_type<nested_stl_bad>);
static_assert(!shm_safe_type<std::string>);
static_assert(!shm_safe_type<std::vector<int>>);
static_assert(!shm_safe_type<std::unordered_map<int, int>>);
static_assert(!shm_safe_type<std::mutex>);
static_assert(!shm_safe_type<std::variant<int, void *>>);

uint64_t sample_noexcept_fn(uint64_t) noexcept { return 0; }
uint64_t sample_var_noexcept_fn(uint64_t, ...) noexcept { return 0; }
uint64_t sample_throw_fn(uint64_t) { return 0; }
uint64_t sample_var_throw_fn(uint64_t, ...) { return 0; }
template <typename T = bpftime_helper_fn>
constexpr bool helper_fn_has_public_raw_v = requires(T f) { f.raw; };
static_assert(std::is_constructible_v<bpftime_helper_fn, decltype(&sample_noexcept_fn)>);
static_assert(std::is_constructible_v<bpftime_helper_fn, decltype(&sample_var_noexcept_fn)>);
static_assert(!std::is_constructible_v<bpftime_helper_fn, decltype(&sample_throw_fn)>);
static_assert(!std::is_constructible_v<bpftime_helper_fn, decltype(&sample_var_throw_fn)>);
static_assert(!std::is_constructible_v<bpftime_helper_fn, void *>);
static_assert(!std::is_aggregate_v<bpftime_helper_fn> && !helper_fn_has_public_raw_v<>);
static_assert(std::is_nothrow_invocable_v<
	      decltype(attach::signal_callback_context::override_return),
	      uint64_t, uint64_t>);

} // namespace

TEST_CASE("shm_construct and shm_init_ctx survive creator unmap on LPM trie",
	  "[shm_safe]")
{
	const std::string shm_name =
		"bpftime_test_shm_safe_" + std::to_string(getpid());
	shm_remove cleaner{ shm_name };

	struct lpm_key4 {
		uint32_t prefixlen;
		uint8_t ip[4];
	};

	managed_shared_memory peer;
	REQUIRE(peer.get_free_memory() == 0);
	REQUIRE(peer.get_num_named_objects() == 0);
	{
		managed_shared_memory creator(create_only, shm_name.c_str(),
					      1 << 20);
		auto *trie = shm_construct<lpm_trie_storage>(
			creator, "test_lpm", shm_init_ctx(creator),
			static_cast<unsigned int>(sizeof(lpm_key4)), 8u, 64u);
		REQUIRE(trie != nullptr);

		lpm_key4 k{ 24, { 10, 0, 1, 0 } };
		uint64_t v = 0x123456789abcdef0ULL;
		REQUIRE(with_robust_shm_lock(
				true, true, trie->write_lock,
				[&]() -> long {
					return bpftime_runtime_rs_lpm_update(
						trie->pool.data(), &k, &v, 0);
				},
				"lpm_trie") == 0);
		peer = managed_shared_memory(open_only, shm_name.c_str());
		REQUIRE(peer.get_address() != creator.get_address());
	}

	auto found = peer.find<lpm_trie_storage>("test_lpm");
	REQUIRE(found.first != nullptr);

	lpm_key4 probe{ 32, { 10, 0, 1, 42 } };
	auto *val = static_cast<uint64_t *>(
		bpftime_runtime_rs_lpm_lookup(found.first->pool.data(), &probe,
					      nullptr));
	REQUIRE(val != nullptr);
	REQUIRE(*val == 0x123456789abcdef0ULL);

	lpm_key4 k2{ 16, { 10, 0, 0, 0 } };
	uint64_t v2 = 0xfeedfacecafebeefULL;
	REQUIRE(with_robust_shm_lock(
			true, true, found.first->write_lock,
			[&]() -> long {
				return bpftime_runtime_rs_lpm_update(
					found.first->pool.data(), &k2, &v2, 0);
			},
			"lpm_trie") == 0);

	lpm_key4 del_k{ 24, { 10, 0, 1, 0 } };
	REQUIRE(with_robust_shm_lock(
			true, true, found.first->write_lock,
			[&]() -> long {
				return bpftime_runtime_rs_lpm_delete(
					found.first->pool.data(), &del_k);
			},
			"lpm_trie") == 0);

	auto *fallback = static_cast<uint64_t *>(
		bpftime_runtime_rs_lpm_lookup(found.first->pool.data(), &probe,
					      nullptr));
	REQUIRE(fallback != nullptr);
	REQUIRE(*fallback == 0xfeedfacecafebeefULL);

	peer.destroy_ptr(found.first);
}

TEST_CASE("Read-only peers see published arrays and released spans coalesce",
	  "[shm_safe]")
{
	test_managed_shm fixture("bpftime-flat", 8192);
	auto &seg = fixture.shm;
	const auto free = seg.get_free_memory();
	auto *a = seg.construct<uint64_t>("values")[256](42);
	auto *b = seg.construct<uint64_t>(anonymous_instance)[256]();
	managed_shared_memory peer(open_read_only,
				   ("/" + fixture.name).c_str());
	auto [p, count] = peer.find<uint64_t>("values");
	REQUIRE(count == 256);
	REQUIRE(p != a);
	REQUIRE(p[255] == 42);
	REQUIRE(peer.allocate(1) == nullptr);
	REQUIRE_FALSE(peer.destroy<uint64_t>("values"));
	REQUIRE(seg.destroy<uint64_t>("values"));
	seg.destroy_ptr(b);
	seg.deallocate(b); // A repeat release must not credit the span twice.
	REQUIRE(peer.get_free_memory() == free);
	seg.deallocate(seg.allocate(free - 64));
}

TEST_CASE("Concurrent find_or_construct rolls back the losing allocation",
	  "[shm_safe]")
{
	struct entry {
		explicit entry(std::barrier<> &both)
		{
			both.arrive_and_wait();
		}
	};
	test_managed_shm fixture("bpftime-race", 8192);
	auto &seg = fixture.shm;
	auto free = seg.get_free_memory();
	std::barrier both(2);
	auto create = [&] {
		return seg.find_or_construct<entry>("root")(both);
	};
	auto other = std::async(std::launch::async, create);
	auto *p = create();
	REQUIRE(other.get() == p);
	REQUIRE(seg.get_num_named_objects() == 1);
	seg.destroy_ptr(p);
	REQUIRE(seg.get_free_memory() == free);
}

TEST_CASE("stack_trace_map allocates only at creation, never in fill_stack_trace",
	  "[shm_safe][helper][noexcept]")
{
	const std::string name =
		"bpftime_noexcept_oom_" + std::to_string(getpid());
	shm_remove cleaner{ name };
	managed_shared_memory seg(create_only, name.c_str(), 128 * 1024);
	auto *st = seg.construct<stack_trace_map_data>("st")(seg, sizeof(uint32_t), 64 * sizeof(uint64_t), 16);
	StackTraceMap h{ st->max_entries, st->max_stack_entries, st->pool_size, st->max_stack_entries + 1,
			 st->buckets.data(), st->slots.data(), &st->free_head };
	const auto free_before = seg.get_free_memory();
	std::vector<uint64_t> frames(64, 0x1000);
	for (uint64_t i = 1; i <= 64; ++i) {
		frames[0] = i;
		int rc = bpftime_rs_stacktrace_fill(&h, frames.data(), frames.size(), false, false);
		REQUIRE((rc >= 0 || rc == -EEXIST));
	}
	REQUIRE(seg.get_free_memory() == free_before);
	seg.destroy_ptr(st);
}

TEST_CASE("process_local_slot_table direct-indexes slots with rollback and eviction",
	  "[shm_safe]")
{
	static process_local_slot_table<int, 16> tbl{};
	int pfd[2] = { -1, -1 };
	REQUIRE(pipe(pfd) == 0);
	constexpr shm_map_slot s1 = 3;
	constexpr shm_map_slot s2 = 7;
	constexpr uint32_t id1 = 1001, id2 = 1002, id3 = 1003;
	int calls = 0, err = 0;
	int *e1 = tbl.get_or_init(s1, id1, [&](int &o) noexcept {
		++calls;
		o = pfd[0];
		return 0;
	});
	REQUIRE((e1 && *e1 == pfd[0]));
	REQUIRE(tbl.get_or_init(s1, id1, [&](int &) noexcept {
		++calls;
		return 0;
	}) == e1);
	REQUIRE(calls == 1);
	int *e2 = tbl.get_or_init(s2, id2, [](int &o) noexcept { o = 77; return 0; });
	REQUIRE((e2 && *e2 == 77 && tbl.find(s1, id1) == e1));

	// A failed initializer rolls the slot back to empty, and the same
	// slot can be initialized again afterwards.
	constexpr shm_map_slot s3 = 11;
	REQUIRE(tbl.get_or_init(s3, id3, [](int &) noexcept { return -ENOENT; },
				&err) == nullptr);
	REQUIRE(err == -ENOENT);
	REQUIRE(tbl.get_or_init(s3, id3, [](int &o) noexcept { o = 88; return 0; }) != nullptr);

	// Slots outside the fixed capacity fail without touching the table.
	REQUIRE(tbl.get_or_init(16, id1, [](int &) noexcept { return 0; },
				&err) == nullptr);
	REQUIRE(tbl.find(16, id1) == nullptr);

	tbl.evict(s1, [](int &fd) noexcept { close(fd); fd = -1; });
	errno = 0;
	REQUIRE((fcntl(pfd[0], F_GETFD) == -1 && errno == EBADF));
	REQUIRE((tbl.find(s1, id1) == nullptr && tbl.find(s2, id2) == e2));
	tbl.evict(s2, [](int &) noexcept {});
	tbl.evict(s3, [](int &) noexcept {});
	close(pfd[1]);
}

TEST_CASE("process_local_slot_table rejects a recycled slot with a stale identity",
	  "[shm_safe]")
{
	static process_local_slot_table<int, 8> tbl{};
	constexpr shm_map_slot slot = 4;
	constexpr uint32_t map_a = 11, map_b = 22;
	// Slot N was populated for map A and never evicted in this process,
	// then the handler slot was recycled for a different map B.
	int *a = tbl.get_or_init(slot, map_a,
				 [](int &o) noexcept { o = 5; return 0; });
	int err = 0;
	REQUIRE(a != nullptr);
	REQUIRE(tbl.find(slot, map_b) == nullptr);
	REQUIRE(tbl.get_or_init(slot, map_b,
				[](int &o) noexcept { o = 6; return 0; },
				&err) == nullptr);
	REQUIRE(err == -ESTALE);
	REQUIRE(tbl.find(slot, map_a) == a);
}

#if defined(__linux__) && defined(BPFTIME_BUILD_WITH_LIBBPF)
TEST_CASE("kernel-user maps isolate local handles outside SHM", "[shm_safe]")
{
	const std::string name = "bpftime_test_ku_" + std::to_string(getpid());
	shm_remove cleaner{ name };
	uint32_t k = 2;
	uint64_t v = 0xdeadbeefcafebabeULL;
	{
		managed_shared_memory creator(create_only, name.c_str(), 1 << 20);
		auto *arr = shm_construct<kernel_user_map_impl>(
			creator, "arr", shm_init_ctx(creator), shm_map_slot{ 1 },
			bpftime::bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY, -1, 8u,
			4u);
		REQUIRE(arr->elem_update(&k, &v, 0) == 0);
		shm_construct<kernel_user_map_impl>(
			creator, "arr_bad", shm_init_ctx(creator),
			shm_map_slot{ 2 },
			bpftime::bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_ARRAY,
			0x7fffffff, 8u, 4u);
		shm_construct<kernel_user_map_impl>(
			creator, "hash_bad", shm_init_ctx(creator),
			shm_map_slot{ 3 },
			bpftime::bpf_map_type::BPF_MAP_TYPE_KERNEL_USER_HASH,
			0x7fffffff, 0u, 0u);
	}
	managed_shared_memory peer(open_only, name.c_str());
	auto *arr = peer.find<kernel_user_map_impl>("arr").first;
	auto *bad_arr = peer.find<kernel_user_map_impl>("arr_bad").first;
	auto *bad_hash = peer.find<kernel_user_map_impl>("hash_bad").first;
	REQUIRE((arr && *static_cast<uint64_t *>(arr->elem_lookup(&k)) == v));
	REQUIRE(bad_arr->elem_lookup(&k) == nullptr);
	const long rc = bad_hash->elem_delete(&k);
	REQUIRE((rc < 0 && bad_hash->map_get_next_key(nullptr, &k) == rc));
	peer.destroy_ptr(bad_hash);
	peer.destroy_ptr(bad_arr);
	peer.destroy_ptr(arr);
}
#endif
