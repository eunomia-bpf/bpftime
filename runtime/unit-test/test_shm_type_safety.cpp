/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_shm.hpp"
#if defined(__linux__) && defined(BPFTIME_BUILD_WITH_LIBBPF)
#include "bpf_map/shared/kernel_user_map.hpp"
#include "bpf_map/shared/perf_event_array_kernel_user.hpp"
#endif
#include "bpf_map/userspace/lpm_trie_map.hpp"
#include "bpf_map/userspace/stack_trace_map.hpp"
#include "bpftime_helper_group.hpp"
#include "bpftime_shm_safe.hpp"
#include "handler/handler_manager.hpp"
#include "bpftime_flat_shm.hpp"
#if defined(__linux__)
#include <dirent.h>
#endif
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
#include "bpf_attach_ctx.hpp"
#endif
#include <catch2/catch_test_macros.hpp>
#include <cerrno>
#include <fcntl.h>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <variant>
#include <vector>

using namespace bpftime;
using namespace boost::interprocess;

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
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
static_assert(shm_safe_type<cuda::HelperCallRequest>);
static_assert(shm_safe_type<cuda::HelperCallResponse>);
static_assert(shm_safe_type<cuda::CommSharedMem>);
#endif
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

struct shm_segment_cleaner {
	std::string name;
	~shm_segment_cleaner()
	{
		shared_memory_object::remove(name.c_str());
	}
};

} // namespace

TEST_CASE("shm_construct and shm_init_ctx survive creator unmap on LPM trie",
	  "[shm_safe]")
{
	const std::string shm_name =
		"bpftime_test_shm_safe_" + std::to_string(getpid());
	shared_memory_object::remove(shm_name.c_str());
	shm_segment_cleaner cleaner{ shm_name };

	struct lpm_key4 {
		uint32_t prefixlen;
		uint8_t ip[4];
	};

	{
		managed_shared_memory creator(create_only, shm_name.c_str(),
					      1 << 20);
		auto *trie = shm_construct<lpm_trie_map_impl>(
			creator, "test_lpm", shm_init_ctx(creator),
			static_cast<unsigned int>(sizeof(lpm_key4)), 8u, 64u);
		REQUIRE(trie != nullptr);

		lpm_key4 k{ 24, { 10, 0, 1, 0 } };
		uint64_t v = 0x123456789abcdef0ULL;
		REQUIRE(trie->elem_update(&k, &v, 0) == 0);
	}

	managed_shared_memory peer(open_only, shm_name.c_str());
	auto found = peer.find<lpm_trie_map_impl>("test_lpm");
	REQUIRE(found.first != nullptr);

	lpm_key4 probe{ 32, { 10, 0, 1, 42 } };
	auto *val = static_cast<uint64_t *>(found.first->elem_lookup(&probe));
	REQUIRE(val != nullptr);
	REQUIRE(*val == 0x123456789abcdef0ULL);

	lpm_key4 k2{ 16, { 10, 0, 0, 0 } };
	uint64_t v2 = 0xfeedfacecafebeefULL;
	REQUIRE(found.first->elem_update(&k2, &v2, 0) == 0);

	lpm_key4 del_k{ 24, { 10, 0, 1, 0 } };
	REQUIRE(found.first->elem_delete(&del_k) == 0);

	auto *fallback =
		static_cast<uint64_t *>(found.first->elem_lookup(&probe));
	REQUIRE(fallback != nullptr);
	REQUIRE(*fallback == 0xfeedfacecafebeefULL);

	peer.destroy_ptr(found.first);
}

TEST_CASE("stack_trace_map allocates only at creation, never in fill_stack_trace",
	  "[shm_safe][helper][noexcept]")
{
	const std::string name =
		"bpftime_noexcept_oom_" + std::to_string(getpid());
	shm_segment_cleaner cleaner{ name };
	shared_memory_object::remove(name.c_str());
	managed_shared_memory seg(create_only, name.c_str(), 128 * 1024);
	auto *st = seg.construct<stack_trace_map_impl>("st")(
		seg, sizeof(uint32_t), 64 * sizeof(uint64_t), 16);
	const auto free_before = seg.get_free_memory();
	std::vector<uint64_t> frames(64, 0x1000);
	for (uint64_t i = 1; i <= 64; ++i) {
		frames[0] = i;
		int rc = st->fill_stack_trace(frames.data(), frames.size(),
					      false, false);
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
	shared_memory_object::remove(name.c_str());
	shm_segment_cleaner cleaner{ name };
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

#if defined(__linux__)
namespace
{
// Count /dev/shm entries whose name starts with the session prefix. The flat
// design leaves exactly two: the managed segment and its "_data" segment.
size_t count_session_shm_files(const std::string &prefix)
{
	size_t count = 0;
	DIR *dir = opendir("/dev/shm");
	if (dir == nullptr)
		return 0;
	while (dirent *entry = readdir(dir)) {
		if (strncmp(entry->d_name, prefix.c_str(), prefix.size()) == 0)
			++count;
	}
	closedir(dir);
	return count;
}

int collect_sample(void *ctx, void *data, size_t len)
{
	auto *out = static_cast<std::vector<uint8_t> *>(ctx);
	out->assign(static_cast<uint8_t *>(data),
		    static_cast<uint8_t *>(data) + len);
	return 0;
}
} // namespace

TEST_CASE("ringbuf and software perf buffers share one flat shm segment",
	  "[shm_safe][shm]")
{
	const std::string name =
		"bpftime_flat_shm_test_" + std::to_string(getpid());
	shm_segment_cleaner cleaner{ name };
	flat_shm_unlink_base(name.c_str());

	managed_shared_memory shm(create_only, name.c_str(), 4 * 1024 * 1024);

	void *first_base = nullptr;
	REQUIRE(flat_shm_attach(name.c_str(), shm.get_size(), false,
				&first_base) == 0);
	// A repeat attach is served from the process-local cached mapping: the
	// segment is mapped exactly once per process.
	void *second_base = nullptr;
	REQUIRE(flat_shm_attach(name.c_str(), shm.get_size(), false,
				&second_base) == 0);
	REQUIRE(first_base == second_base);

	constexpr uint32_t ring_capacity = 4096;
	constexpr int ring_fd = 17;
	uint64_t first_ring_offset = 0;
	{
		ringbuf_map_impl ring(ring_capacity, shm, name.c_str());
		void *consumer_page = ring.get_consumer_page();
		REQUIRE(consumer_page != nullptr);
		REQUIRE(flat_shm_contains(consumer_page));
		first_ring_offset =
			reinterpret_cast<uint8_t *>(consumer_page) -
			static_cast<uint8_t *>(flat_shm_base());

		// Real reserve/submit/fetch round trip through the ring.
		const std::string payload = "flat-shm-ring-payload";
		void *sample = ring.reserve(payload.size(), ring_fd);
		REQUIRE(sample != nullptr);
		std::memcpy(sample, payload.data(), payload.size());
		ring.submit(sample, false);
		std::vector<uint8_t> received;
		REQUIRE(ring.fetch_data(collect_sample, &received) == 1);
		REQUIRE(std::string(received.begin(), received.end()) ==
			payload);
	}

	// A second, equally sized ring created after the first was destroyed
	// reuses the recycled range instead of extending the segment.
	{
		ringbuf_map_impl ring(ring_capacity, shm, name.c_str());
		void *consumer_page = ring.get_consumer_page();
		REQUIRE(consumer_page != nullptr);
		const uint64_t reused_offset =
			reinterpret_cast<uint8_t *>(consumer_page) -
			static_cast<uint8_t *>(flat_shm_base());
		REQUIRE(reused_offset == first_ring_offset);

		auto *perf = shm.construct<software_perf_event_data>(
			"flat_perf")(0, 0, 0, shm, name.c_str());
		REQUIRE(perf != nullptr);
		const size_t perf_ring = 1024 * 1024;
		void *perf_buffer =
			perf->ensure_mmap_buffer(getpagesize() + perf_ring);
		REQUIRE(perf_buffer != nullptr);
		REQUIRE(flat_shm_contains(perf_buffer));
		REQUIRE(perf->get_header_ref().data_size == perf_ring);

		const std::string event = "perf-event-payload";
		REQUIRE(perf->output_data(event.data(), event.size()) == 0);
		REQUIRE(perf->has_data());
		shm.destroy_ptr(perf);
	}

	// No per-object shm files: only the managed and "_data" segments exist,
	// both of which are removed at teardown with zero /dev/shm residue.
	REQUIRE(count_session_shm_files(name) == 2);
	flat_shm_unlink_base(name.c_str());
	REQUIRE(count_session_shm_files(name) == 1);
}
#endif
