/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include "bpf_map/userspace/lpm_trie_map.hpp"
#include "bpftime_handler.hpp"
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include "../common_def.hpp"
#include "linux/bpf.h"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <atomic>
#include <cerrno>
#include <csignal>
#include <chrono>
#include <cstring>
#include <string>
#include <sys/mman.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <array>
#include <algorithm>
#include <cstdint>
#include <numeric>
#include <vector>

using bpftime::lpm_trie_map_impl;

namespace
{
struct ipv4_key {
	uint32_t prefixlen;
	uint8_t ip[4];
};

ipv4_key k4(uint8_t a, uint8_t b, uint8_t c, uint8_t d, uint32_t plen)
{
	return ipv4_key{ plen, { a, b, c, d } };
}

bool one_of(const void *v, const std::vector<uint32_t> &allowed)
{
	if (v == nullptr)
		return false;
	uint32_t got;
	std::memcpy(&got, v, sizeof(got));
	for (uint32_t a : allowed)
		if (got == a)
			return true;
	return false;
}
} // namespace

TEST_CASE("LPM trie lookups never fail while a writer inserts and deletes",
	  "[lpm_trie][lockfree]")
{
	const std::string name = "LPMLockFreeChurn-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 4 << 20);
	// 1024 entries: the 2048-node pool keeps about 2000 freed nodes queued,
	// so a node is recycled at least about 1000 writes after its free.
	auto *trie = shm.construct<lpm_trie_map_impl>("lpm")(
		shm, sizeof(ipv4_key), sizeof(uint32_t), 1024);
	REQUIRE(trie != nullptr);

	auto put = [&](ipv4_key k, uint32_t v) {
		return trie->elem_update(&k, &v, BPF_ANY);
	};
	REQUIRE(put(k4(10, 0, 0, 0, 8), 8) == 0);
	REQUIRE(put(k4(10, 1, 0, 0, 16), 16) == 0);

	// Churned prefixes sit on the probes' paths, so readers walk through
	// nodes that are being linked, unlinked and recycled.
	const std::vector<std::pair<ipv4_key, uint32_t> > churn = {
		{ k4(10, 1, 5, 0, 24), 24 },   { k4(10, 1, 5, 0, 28), 28 },
		{ k4(10, 1, 5, 7, 32), 32 },   { k4(10, 1, 4, 0, 24), 1024 },
		{ k4(10, 1, 128, 0, 17), 17 },
	};
	struct probe {
		ipv4_key key;
		std::vector<uint32_t> allowed;
	};
	const probe probes[] = {
		{ k4(10, 1, 5, 7, 32), { 16, 24, 28, 32 } },
		{ k4(10, 1, 4, 9, 32), { 16, 1024 } },
		{ k4(10, 3, 0, 1, 32), { 8 } },
	};

	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> lookups{ 0 }, nulls{ 0 }, wrong{ 0 }, stale{ 0 },
		write_errors{ 0 };
	std::vector<std::thread> readers;
	for (int t = 0; t < 4; ++t)
		readers.emplace_back([&]() {
			while (!stop.load(std::memory_order_relaxed)) {
				for (const probe &p : probes) {
					const auto t0 = std::chrono::steady_clock::now();
					const void *v = trie->elem_lookup(&p.key);
					if (v == nullptr) {
						nulls.fetch_add(1);
						continue;
					}
					if (one_of(v, p.allowed))
						continue;
					// Another key's value means the node was
					// recycled after the lookup returned. That needs
					// the free queue to cycle, so it is only legitimate
					// for a reader stalled far longer than a lookup.
					if (!one_of(v, { 8, 16, 17, 24, 28, 32, 1024 }) ||
					    std::chrono::steady_clock::now() - t0 <
						    std::chrono::microseconds(20))
						wrong.fetch_add(1);
					else
						stale.fetch_add(1);
				}
				lookups.fetch_add(3, std::memory_order_relaxed);
			}
		});

	for (int round = 0; round < 20000; ++round) {
		for (auto &[k, v] : churn)
			if (put(k, v) != 0)
				write_errors.fetch_add(1);
		for (size_t i = 0; i < churn.size(); ++i) {
			auto k = churn[round % 2 ? i : churn.size() - 1 - i].first;
			if (trie->elem_delete(&k) != 0)
				write_errors.fetch_add(1);
		}
	}
	stop.store(true);
	for (auto &t : readers)
		t.join();

	INFO("lookups=" << lookups.load() << " nulls=" << nulls.load()
			<< " wrong=" << wrong.load() << " stale=" << stale.load()
			<< " write_errors=" << write_errors.load());
	REQUIRE(lookups.load() > 0);
	REQUIRE(write_errors.load() == 0);
	REQUIRE(nulls.load() == 0);
	REQUIRE(wrong.load() == 0);
	REQUIRE(bpftime::get_shm_trylock_skip_count() == skips_before);
	REQUIRE(trie->get_current_entries() == 2);
	REQUIRE(one_of(trie->elem_lookup(&probes[0].key), { 16 }));
	shm.destroy_ptr(trie);
}

TEST_CASE("LPM trie stays usable after a writer dies mid-update",
	  "[lpm_trie][lockfree][dead_owner]")
{
	const std::string name = "LPMLockFreeDeadWriter-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 1 << 20);
	const long page_sz = sysconf(_SC_PAGESIZE);
	REQUIRE(page_sz >= 4096);
	const size_t val_sz = static_cast<size_t>(page_sz) * 2;
	constexpr unsigned MAX = 8;
	auto *trie = shm.construct<lpm_trie_map_impl>("lpm")(
		shm, sizeof(ipv4_key), val_sz, MAX);
	REQUIRE(trie != nullptr);
	std::vector<uint8_t> good(val_sz, 0x5a);
	auto base = k4(10, 0, 0, 0, 8);
	REQUIRE(trie->elem_update(&base, good.data(), BPF_ANY) == 0);

	// The child dies with SIGSEGV while copying the value of a new key,
	// holding the write lock, after taking a node but before linking it.
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		std::signal(SIGSEGV, SIG_DFL);
		void *p = mmap(nullptr, val_sz, PROT_READ | PROT_WRITE,
			       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
		if (p == MAP_FAILED ||
		    mprotect(static_cast<uint8_t *>(p) + page_sz, page_sz,
			     PROT_NONE) != 0)
			_exit(2);
		auto k = k4(10, 1, 0, 0, 16);
		(void)trie->elem_update(&k, p, BPF_ANY);
		_exit(0);
	}
	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE_FALSE((WIFEXITED(status) && WEXITSTATUS(status) == 0));

	// The tree is intact and the lock is recovered, not poisoned: the
	// helper (try_lock) path writes at once.
	auto k16 = k4(10, 1, 0, 0, 16);
	auto probe = k4(10, 1, 2, 3, 32);
	REQUIRE(trie->get_current_entries() == 1);
	REQUIRE(trie->elem_lookup(&k16) != nullptr); // falls back to the /8
	REQUIRE(trie->elem_update(&k16, good.data(), BPF_ANY, false) == 0);
	REQUIRE(trie->elem_lookup(&probe) != nullptr);
	REQUIRE(trie->elem_delete(&k16, false) == 0);
	REQUIRE(trie->elem_delete(&base, true) == 0);
	REQUIRE(trie->get_current_entries() == 0);

	// The one node the dead writer took is leaked. MAX host routes need
	// 2 * MAX - 1 nodes, which the remaining pool still holds.
	for (uint8_t i = 0; i < MAX; ++i) {
		auto k = k4(10, 2, 0, i, 32);
		REQUIRE(trie->elem_update(&k, good.data(), BPF_NOEXIST) == 0);
	}
	auto extra = k4(10, 3, 0, 0, 32);
	errno = 0;
	REQUIRE(trie->elem_update(&extra, good.data(), BPF_ANY) == -1);
	REQUIRE(errno == ENOSPC);
	for (uint8_t i = 0; i < MAX; ++i) {
		auto k = k4(10, 2, 0, i, 32);
		REQUIRE(trie->elem_lookup(&k) != nullptr);
	}
	shm.destroy_ptr(trie);
}

TEST_CASE("LPM trie helper lookups from many threads of one process never skip",
	  "[lpm_trie][lockfree]")
{
	const std::string name = "LPMLockFreeSamePid-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 4 << 20);
	constexpr int MAP_FD = 1;
	auto *mgr = shm.construct<bpftime::handler_manager>("LPMSamePidMgr")(
		shm, MIN_MAX_FD_COUNT);
	REQUIRE(mgr != nullptr);
	REQUIRE(mgr->set_handler(
			MAP_FD,
			bpftime::bpf_map_handler(
				MAP_FD,
				(int)bpftime::bpf_map_type::BPF_MAP_TYPE_LPM_TRIE,
				sizeof(ipv4_key), sizeof(uint32_t), 100,
				BPF_F_NO_PREALLOC, "lpm_same_pid", shm),
			shm) == MAP_FD);
	auto &map = std::get<bpftime::bpf_map_handler>((*mgr)[MAP_FD]);
	REQUIRE(const_cast<bpftime::bpf_map_handler &>(map).map_init(shm) == 0);

	auto k16 = k4(192, 168, 0, 0, 16), k24 = k4(192, 168, 1, 0, 24);
	uint32_t one = 1, two = 2;
	REQUIRE(map.map_update_elem(&k16, &one, 0, true) == 0);
	REQUIRE(map.map_update_elem(&k24, &two, 0, true) == 0);
	const auto probe = k4(192, 168, 1, 7, 32);

	// Helper-path lookups used to trylock map_lock and returned NULL
	// whenever another thread of the process held it.
	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> failures{ 0 };
	std::thread writer([&]() {
		while (!stop.load(std::memory_order_relaxed))
			if (map.map_update_elem(&k24, &two, BPF_EXIST, false) != 0)
				failures.fetch_add(1);
	});
	std::vector<std::thread> readers;
	for (int t = 0; t < 8; ++t)
		readers.emplace_back([&]() {
			for (int i = 0; i < 50000; ++i)
				if (!one_of(map.map_lookup_elem(&probe, false),
					    { 2 }))
					failures.fetch_add(1);
		});
	for (auto &t : readers)
		t.join();
	stop.store(true);
	writer.join();

	REQUIRE(failures.load() == 0);
	REQUIRE(bpftime::get_shm_trylock_skip_count() == skips_before);
	mgr->clear_all(shm);
	shm.destroy_ptr(mgr);
}

TEST_CASE("LPM trie word-wise matching across key widths and bit boundaries",
	  "[lpm_trie][wordwise]")
{
	const std::string name = "LPMWordwise-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 8 << 20);

	// Exercise pure-byte (1, 3), 32-bit (4), 32-bit+tail (5, 7),
	// 64-bit (8), 64-bit+tail (9), 64+32 (12), 64+32+tail (13),
	// 2x64 (16), and multi-word (20, 32) data_size layouts.
	const std::vector<uint32_t> widths = { 1, 3, 4, 5, 7, 8, 9, 12, 13, 16,
					       20, 32 };
	for (uint32_t width : widths) {
		const uint32_t key_size = sizeof(uint32_t) + width;
		const uint32_t max_bits = width * 8;
		auto *trie = shm.construct<lpm_trie_map_impl>(
			("trie_" + std::to_string(width)).c_str())(
			bpftime::shm_init_ctx(shm), key_size, sizeof(uint32_t),
			max_bits + 8);

		auto make_key = [&](uint32_t plen, uint8_t fill) {
			std::array<uint8_t, sizeof(uint32_t) + 32> buf;
			buf.fill(fill);
			std::memcpy(buf.data(), &plen, sizeof(plen));
			return buf;
		};
		auto flip_bit = [](std::array<uint8_t, sizeof(uint32_t) + 32> &buf,
				   uint32_t bit) {
			buf[sizeof(uint32_t) + (bit / 8)] ^=
				static_cast<uint8_t>(1u << (7u - (bit % 8)));
		};

		// Insert /0 default route with non-zero trailing host bits.
		uint32_t default_val = 100000 + width;
		auto k0 = make_key(0, 0xaa);
		REQUIRE(trie->elem_update(k0.data(), &default_val, BPF_NOEXIST,
					  true) == 0);

		// Insert a chain of prefixes across every byte/word boundary
		// with non-zero trailing host bits after each prefixlen.
		std::vector<uint32_t> plens;
		for (uint32_t b :
		     { 1u, 7u, 8u, 9u, 31u, 32u, 33u, 63u, 64u, 65u, 95u, 96u,
		       97u, 127u, 128u, max_bits }) {
			if (b <= max_bits &&
			    (plens.empty() || plens.back() != b))
				plens.push_back(b);
		}
		for (uint32_t plen : plens) {
			auto k = make_key(plen, 0x55);
			// Scramble bits strictly past plen: must not affect match.
			for (uint32_t bit = plen; bit < max_bits; ++bit)
				flip_bit(k, bit);
			uint32_t val = plen;
			REQUIRE(trie->elem_update(k.data(), &val, BPF_NOEXIST,
						  true) == 0);
		}

		// Flip each bit position in a full-length probe and verify
		// lookup resolves to the longest prefix <= flipped bit.
		for (uint32_t flip = 0; flip < max_bits; ++flip) {
			auto probe = make_key(max_bits, 0x55);
			flip_bit(probe, flip);
			uint32_t expected = default_val;
			for (uint32_t plen : plens)
				if (plen <= flip)
					expected = plen;
			const void *res = trie->elem_lookup(probe.data());
			REQUIRE(res != nullptr);
			uint32_t got = 0;
			std::memcpy(&got, res, sizeof(got));
			REQUIRE(got == expected);
		}

		// Exact full-length probe matches max_bits.
		auto exact = make_key(max_bits, 0x55);
		const void *res = trie->elem_lookup(exact.data());
		REQUIRE(res != nullptr);
		uint32_t got = 0;
		std::memcpy(&got, res, sizeof(got));
		REQUIRE(got == max_bits);

		// Verify map_get_next_key reads back stored prefix bytes cleanly.
		std::vector<uint8_t> first_key(key_size, 0);
		REQUIRE(trie->map_get_next_key(nullptr, first_key.data()) == 0);
		uint32_t first_plen = 0;
		std::memcpy(&first_plen, first_key.data(), sizeof(first_plen));
		REQUIRE(first_plen <= max_bits);

		shm.destroy_ptr(trie);
	}
}

TEST_CASE("LPM trie 12-byte keys stay race-free under concurrent churn",
	  "[lpm_trie][lockfree][wordwise]")
{
	const std::string name =
		"LPMWordwiseChurn12B-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 8 << 20);

	struct key12 {
		uint32_t prefixlen;
		uint8_t data[12];
	};
	auto make12 = [](uint32_t pid, uint64_t addr, uint32_t plen) {
		key12 k{};
		k.prefixlen = plen;
		k.data[0] = static_cast<uint8_t>(pid >> 24);
		k.data[1] = static_cast<uint8_t>(pid >> 16);
		k.data[2] = static_cast<uint8_t>(pid >> 8);
		k.data[3] = static_cast<uint8_t>(pid);
		for (int i = 0; i < 8; ++i)
			k.data[4 + i] = static_cast<uint8_t>(addr >> (56 - 8 * i));
		return k;
	};

	auto *trie = shm.construct<lpm_trie_map_impl>("trie12")(
		bpftime::shm_init_ctx(shm), sizeof(key12), sizeof(uint32_t),
		512);
	const auto base = make12(42, 0x00007f0000000000ULL, 48);
	const auto sub = make12(42, 0x00007f0012340000ULL, 80);
	const auto probe = make12(42, 0x00007f0012340567ULL, 96);
	uint32_t v_base = 1, v_sub = 2;
	REQUIRE(trie->elem_update(&base, &v_base, BPF_ANY, true) == 0);
	REQUIRE(trie->elem_update(&sub, &v_sub, BPF_ANY, true) == 0);

	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> bad{ 0 };
	std::thread writer([&]() {
		uint32_t seq = 0;
		while (!stop.load(std::memory_order_relaxed)) {
			auto dyn = make12(
				99, 0x00007e0000000000ULL + (uint64_t(seq % 64) << 16),
				80);
			uint32_t val = seq + 10;
			trie->elem_update(&dyn, &val, BPF_ANY, true);
			trie->elem_delete(&dyn, true);
			trie->elem_update(&sub, &v_sub, BPF_EXIST, true);
			++seq;
		}
	});
	std::vector<std::thread> readers;
	for (int t = 0; t < 4; ++t) {
		readers.emplace_back([&]() {
			key12 next{};
			for (int i = 0; i < 40000; ++i) {
				if (!one_of(trie->elem_lookup(&probe), { 1, 2 }))
					bad.fetch_add(1);
				if ((i & 255) == 0) {
					int rc = trie->map_get_next_key(nullptr,
									&next);
					if (rc == 0 && next.prefixlen > 96)
						bad.fetch_add(1);
				}
			}
		});
	}
	for (auto &th : readers)
		th.join();
	stop.store(true);
	writer.join();

	REQUIRE(bad.load() == 0);
	shm.destroy_ptr(trie);
}

TEST_CASE("LPM trie churn recycles freed nodes inside a bounded node-index window",
	  "[lpm_trie][lockfree]")
{
	// The node pool is fully tmpfs-backed at construction, so mincore cannot
	// observe allocation order; instead measure the high-water node-index
	// window through the value pointers elem_lookup returns. A writer that
	// burns never-used nodes first walks the whole 2 * max_entries pool under
	// sustained insert/delete churn, while grace-buffered recycling keeps the
	// working set inside the bounded FIFO grace depth.
	const std::string name = "LPMLockFreeRecycle-" + std::to_string(getpid());
	shm_remove remover{ std::string(name) };
	constexpr unsigned MAX_ENTRIES = 65536;
	constexpr uint32_t POOL_SIZE = 2 * MAX_ENTRIES;
	boost::interprocess::managed_shared_memory shm(
		boost::interprocess::create_only, name.c_str(), 8u << 20);
	auto *trie = shm.construct<lpm_trie_map_impl>("lpm")(
		shm, sizeof(ipv4_key), sizeof(uint32_t), MAX_ENTRIES);
	REQUIRE(trie != nullptr);

	// Anchor prefixes the concurrent readers resolve; the churned /32 routes
	// live under the first anchor, the reader probe under the second.
	uint32_t anchor_val = 42, reader_val = 99;
	auto anchor = k4(10, 0, 0, 0, 8);
	auto reader_anchor = k4(192, 168, 0, 0, 16);
	REQUIRE(trie->elem_update(&anchor, &anchor_val, BPF_ANY) == 0);
	REQUIRE(trie->elem_update(&reader_anchor, &reader_val, BPF_ANY) == 0);

	std::atomic<bool> stop{ false };
	std::atomic<uint64_t> lookups{ 0 }, bad{ 0 };
	std::vector<std::thread> readers;
	for (int t = 0; t < 4; ++t)
		readers.emplace_back([&]() {
			auto probe = k4(192, 168, 9, 9, 32);
			while (!stop.load(std::memory_order_relaxed)) {
				const void *v = trie->elem_lookup(&probe);
				if (!v || !one_of(v, { reader_val }))
					bad.fetch_add(1, std::memory_order_relaxed);
				lookups.fetch_add(1, std::memory_order_relaxed);
			}
		});

	const uint64_t skips_before = bpftime::get_shm_trylock_skip_count();
	uintptr_t lo = UINTPTR_MAX, hi = 0;
	uint64_t stride_gcd = 0;
	constexpr unsigned ROUNDS = 2048, SPAN = 128; // 262144 allocs > POOL_SIZE
	uint32_t seq = 1;
	for (unsigned round = 0; round < ROUNDS; ++round) {
		for (unsigned i = 0; i < SPAN; ++i) {
			auto k = k4(10, (seq >> 16) & 0xff, (seq >> 8) & 0xff,
				    seq & 0xff, 32);
			uint32_t v = seq;
			REQUIRE(trie->elem_update(&k, &v, BPF_ANY) == 0);
			const void *p = trie->elem_lookup(&k);
			REQUIRE(p != nullptr);
			const auto addr = reinterpret_cast<uintptr_t>(p);
			lo = std::min(lo, addr);
			hi = std::max(hi, addr);
			if (addr > lo)
				stride_gcd = std::gcd(stride_gcd, addr - lo);
			REQUIRE(trie->elem_delete(&k) == 0);
			++seq;
		}
	}
	stop.store(true);
	for (auto &t : readers)
		t.join();

	REQUIRE(bad.load() == 0);
	REQUIRE(lookups.load() > 0);
	REQUIRE(bpftime::get_shm_trylock_skip_count() == skips_before);
	REQUIRE(trie->get_current_entries() == 2);
	REQUIRE(one_of(trie->elem_lookup(&anchor), { anchor_val }));

	// Self-calibrate the per-node stride from the observed value addresses,
	// then turn the pointer window into a node-index window. Grace-buffered
	// recycling stays within min(pool / 4, 4096) plus the live entries; a
	// fresh-first allocator would have crossed the entire pool by now.
	REQUIRE(stride_gcd != 0);
	const uint64_t index_span = (hi - lo) / stride_gcd;
	INFO("index_span=" << index_span << " pool=" << POOL_SIZE);
	REQUIRE(index_span < POOL_SIZE / 8);
	shm.destroy_ptr(trie);
}
