/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#include "catch2/catch_test_macros.hpp"
#include "bpftime_runtime_rs.h"

#if defined(__linux__)
#include <cstdio>
#include <signal.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <set>
#include <vector>

namespace
{
// Unique segment name per process and test so parallel runs never collide.
struct shm_name_buf {
	char data[BPFTIME_RS_SHM_NAME_CAP];
	explicit shm_name_buf(const char *tag)
	{
		int n = snprintf(data, sizeof(data),
				 "/bpftime_flat_test_%d_%s", getpid(), tag);
		REQUIRE(n > 0);
		REQUIRE(static_cast<size_t>(n) < sizeof(data));
	}
	operator const char *() const
	{
		return data;
	}
};

struct shm_unlink_guard {
	const char *name;
	~shm_unlink_guard()
	{
		bpftime_rs_region_unlink(name);
	}
};

struct state_segment {
	const char *name;
	bpftime_rs_state_segment *state = nullptr;
	shm_unlink_guard guard;
	explicit state_segment(const char *n) : name(n), guard{ n }
	{
		uint8_t *raw = nullptr;
		REQUIRE(bpftime_rs_region_create(
				name, bpftime_rs_state_size(), &raw) == 0);
		state = reinterpret_cast<bpftime_rs_state_segment *>(raw);
		REQUIRE(bpftime_rs_state_init(state) == 0);
	}
};

extern "C" void collect_pid(int pid, void *ctx)
{
	static_cast<std::set<int> *>(ctx)->insert(pid);
}

std::set<int> snapshot_agents(const state_segment &seg)
{
	std::set<int> out;
	bpftime_rs_pid_iterate(
		bpftime_rs_state_agent_pid_ptr(
			const_cast<bpftime_rs_state_segment *>(seg.state)),
		BPFTIME_RS_AGENT_PID_CAP, collect_pid, &out);
	return out;
}
} // namespace

TEST_CASE("flat PID table keeps idempotent inserts and removals consistent",
	  "[shm]")
{
	state_segment seg(shm_name_buf("pid"));
	int32_t *table = bpftime_rs_state_agent_pid_ptr(seg.state);
	const size_t cap = BPFTIME_RS_AGENT_PID_CAP;
	REQUIRE(bpftime_rs_pid_insert(table, cap, 11) == 1);
	REQUIRE(bpftime_rs_pid_insert(table, cap, 11) == 1); // duplicate no-op
	REQUIRE(bpftime_rs_pid_insert(table, cap, 22) == 1);
	REQUIRE(snapshot_agents(seg) == std::set<int>{ 11, 22 });
	REQUIRE_FALSE(bpftime_rs_pid_insert(table, cap, 0));
	REQUIRE_FALSE(bpftime_rs_pid_insert(table, cap, -1));
	REQUIRE(bpftime_rs_pid_remove(table, cap, 11) == 1);
	REQUIRE(bpftime_rs_pid_remove(table, cap, 11) == 0); // twice: no slot
	REQUIRE(snapshot_agents(seg) == std::set<int>{ 22 });
}

TEST_CASE("flat PID table survives concurrent insert and remove", "[shm]")
{
	state_segment seg(shm_name_buf("concurrent"));
	int32_t *table = bpftime_rs_state_agent_pid_ptr(seg.state);
	const size_t cap = BPFTIME_RS_AGENT_PID_CAP;
	constexpr int kThreads = 8, kPerThread = 16;
	std::vector<std::thread> threads;
	for (int t = 0; t < kThreads; ++t) {
		threads.emplace_back([&, t] {
			int base = t * kPerThread + 1;
			for (int round = 0; round < 200; ++round)
				for (int i = 0; i < kPerThread; ++i) {
					bpftime_rs_pid_insert(table, cap,
							      base + i);
					bpftime_rs_pid_remove(table, cap,
							      base + i);
				}
		});
	}
	for (auto &th : threads)
		th.join();
	REQUIRE(snapshot_agents(seg).empty());
	for (int t = 0; t < kThreads; ++t)
		for (int i = 0; i < kPerThread; ++i)
			REQUIRE(bpftime_rs_pid_insert(table, cap,
						      t * kPerThread + 1 + i));
	REQUIRE(snapshot_agents(seg).size() ==
		static_cast<size_t>(kThreads * kPerThread));
}

TEST_CASE("flat PID table reclaims dead slots before reporting exhaustion",
	  "[shm]")
{
	// A tiny dedicated table living in its own small shm segment.
	shm_name_buf name("reclaim");
	shm_unlink_guard guard{ name };
	constexpr size_t cap = 4;
	const size_t bytes = sizeof(int32_t) * cap;
	uint8_t *raw = nullptr;
	REQUIRE(bpftime_rs_region_create(name, bytes, &raw) == 0);
	int32_t *table = reinterpret_cast<int32_t *>(raw);
	REQUIRE(bpftime_rs_pid_insert(table, cap, getpid()) == 1);
	for (int i = 0; i < 3; ++i) {
		pid_t child = fork();
		REQUIRE(child >= 0);
		if (child == 0)
			_exit(0);
		int status;
		REQUIRE(waitpid(child, &status, 0) == child);
		REQUIRE(bpftime_rs_pid_insert(table, cap, child) == 1);
	}
	// Full of three dead PIDs; the live parent PID must still be admitted.
	REQUIRE(bpftime_rs_pid_insert(table, cap, getppid()) == 1);
	std::set<int> left;
	bpftime_rs_pid_iterate(table, cap, collect_pid, &left);
	REQUIRE(left == std::set<int>{ getpid(), getppid() });
}

TEST_CASE("flat PID table stays usable after a peer is SIGKILLed", "[shm]")
{
	state_segment seg(shm_name_buf("kill"));
	int32_t *table = bpftime_rs_state_agent_pid_ptr(seg.state);
	const size_t cap = BPFTIME_RS_AGENT_PID_CAP;
	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		for (;;) {
			bpftime_rs_pid_insert(table, cap, getpid());
			bpftime_rs_pid_remove(table, cap, getpid());
		}
		_exit(0);
	}
	usleep(50000);
	REQUIRE(kill(child, SIGKILL) == 0);
	int status;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(bpftime_rs_pid_insert(table, cap, getpid()) == 1);
	std::set<int> seen;
	bpftime_rs_pid_iterate(table, cap, collect_pid, &seen);
	REQUIRE(seen.count(getpid()) == 1);
	REQUIRE(bpftime_rs_pid_remove(table, cap, getpid()) == 1);
}

TEST_CASE("PROT_READ ctrl mapping traps agent writes with SIGSEGV while "
	  "server metadata stays intact",
	  "[shm]")
{
	shm_name_buf name("ctrl");
	shm_unlink_guard guard{ name };
	const size_t bytes = bpftime_rs_ctrl_size();

	// "Server": RW mapping, initialized with one published map slot.
	uint8_t *server_raw = nullptr;
	REQUIRE(bpftime_rs_region_create(name, bytes, &server_raw) == 0);
	auto *server_ctrl =
		reinterpret_cast<bpftime_rs_ctrl_segment *>(server_raw);
	REQUIRE(bpftime_rs_ctrl_init(server_ctrl, 7) == 0);
	REQUIRE(bpftime_rs_ctrl_slot_set(
			server_ctrl, 3, BPFTIME_RS_KIND_MAP,
			/*type_id*/ 1, /*flags*/ 2, /*key_size*/ 4,
			/*value_size*/ 8, /*max_entries*/ 128,
			/*object_gen*/ 9, /*object_bytes*/ 4096,
			"protected_map") == 0);

	pid_t child = fork();
	REQUIRE(child >= 0);
	if (child == 0) {
		// "Agent": map the same segment read-only, exactly like the
		// SHM_OPEN_ONLY path of bpftime_shm.
		uint8_t *agent_raw = nullptr;
		if (bpftime_rs_region_map(name, bytes, /*writable=*/0,
					  &agent_raw) != 0)
			_exit(10);
		volatile uint8_t *read_only = agent_raw;
		// A read is fine.
		if (read_only[0] == 0xFE)
			_exit(11);
		// Reset SIGSEGV to its default disposition, overriding any
		// handler inherited from the test harness, so the faulting
		// write terminates this child with SIGSEGV rather than being
		// caught. The parent then observes WIFSIGNALED + SIGSEGV.
		struct sigaction sa { };
		sa.sa_handler = SIG_DFL;
		sigemptyset(&sa.sa_mask);
		sa.sa_flags = 0;
		sigaction(SIGSEGV, &sa, nullptr);
		// The corrupting write must trap locally instead of reaching
		// shared metadata. With SIG_DFL the kernel terminates the
		// child on this instruction.
		read_only[0] = 0xEE;
		_exit(0); // unreachable when PROT_READ works
	}

	int status = 0;
	REQUIRE(waitpid(child, &status, 0) == child);
	REQUIRE(WIFSIGNALED(status));
	REQUIRE(WTERMSIG(status) == SIGSEGV);

	// The server mapping and its published slot are untouched.
	bpftime_rs_ctrl_slot_view view{ };
	REQUIRE(bpftime_rs_ctrl_slot_get(server_ctrl, 3, &view) ==
		BPFTIME_RS_KIND_MAP);
	REQUIRE(view.type_id == 1);
	REQUIRE(view.flags == 2);
	REQUIRE(view.key_size == 4);
	REQUIRE(view.value_size == 8);
	REQUIRE(view.max_entries == 128);
	REQUIRE(view.object_gen == 9);
	REQUIRE(view.object_bytes == 4096);
	REQUIRE(bpftime_rs_ctrl_name_eq(server_ctrl, 3, "protected_map") == 1);
	REQUIRE(bpftime_rs_ctrl_is_allocated(server_ctrl, 3) == 1);
}

TEST_CASE("per-object region is pre-mapped once and served without syscalls",
	  "[shm]")
{
	shm_name_buf prefix("obj");
	shm_unlink_guard guard{ prefix };
	constexpr size_t slot = 7;
	constexpr uint64_t gen = 13;
	constexpr size_t bytes = 4096;

	char object_name[BPFTIME_RS_SHM_NAME_CAP];
	REQUIRE(bpftime_rs_build_object_name(
			reinterpret_cast<uint8_t *>(object_name), prefix,
			gen) >= 0);
	uint8_t *server_ptr = nullptr;
	REQUIRE(bpftime_rs_region_create(object_name, bytes, &server_ptr) == 0);
	server_ptr[0] = 0x5A;

	// Cold path: one map, cached in the fixed direct-index table.
	auto *table = new bpftime_rs_region_table;
	REQUIRE(bpftime_rs_region_table_reset(table) == 0);
	uint8_t *mapped = nullptr;
	REQUIRE(bpftime_rs_region_map(object_name, bytes, 1, &mapped) == 0);
	REQUIRE(bpftime_rs_region_table_insert(table, slot, gen, mapped,
					      bytes) == 0);
	// Hot path: indexed fetch only, no syscall, generation-checked.
	REQUIRE(bpftime_rs_region_table_get(table, slot, gen) == mapped);
	REQUIRE(bpftime_rs_region_table_get(table, slot, gen + 1) == nullptr);
	REQUIRE(bpftime_rs_region_table_get(table, slot + 1, gen) == nullptr);
	REQUIRE(bpftime_rs_region_table_get(table, slot, gen)[0] == 0x5A);
	delete table;
	bpftime_rs_region_unmap(mapped, bytes);
	bpftime_rs_region_unmap(server_ptr, bytes);
}
#endif
