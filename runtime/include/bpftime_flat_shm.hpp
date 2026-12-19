/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2026, bpftime contributors
 * All rights reserved.
 */
#ifndef BPFTIME_FLAT_SHM_HPP
#define BPFTIME_FLAT_SHM_HPP

// C++ owner of the flat POSIX `<prefix>_ctrl` / `<prefix>_state` segments and
// the process-local per-object pre-map table. Every mechanism is implemented
// by the no_std Rust core behind bpftime_runtime_rs.h; this wrapper only holds
// fixed buffers and raw mappings. It is trivially destructible (it lives in
// the bpftime_shm union holder), heap-free and silent: mappings are released
// explicitly through close_mappings(), and errno is never assigned here.

#include "bpftime_runtime_rs.h"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>

namespace bpftime
{

// Namespace-scope C-ABI callback: extern "C" is illegal on class members.
extern "C" inline void bpftime_rs_pid_trampoline(int pid, void *ctx)
{
	(*static_cast<std::function<void(int)> *>(ctx))(pid);
}

class flat_shm_layout {
    public:
	flat_shm_layout() noexcept
	{
		prefix[0] = 0;
		bpftime_rs_region_table_reset(&region_table);
	}

	// Server: create fresh zero-filled segments. A stale object left by a
	// killed holder (EEXIST) is reclaimed by the Rust core.
	int create_fresh(const char *shm_name) noexcept
	{
		int rc = store_prefix(shm_name);
		if (rc != 0)
			return rc;
		ctrl_writable = true;
		char name[BPFTIME_RS_SHM_NAME_CAP];
		ctrl_bytes = bpftime_rs_ctrl_size();
		state_bytes = bpftime_rs_state_size();
		rc = build_name(name, "_ctrl");
		if (rc != 0)
			return rc;
		rc = bpftime_rs_region_create(
			name, ctrl_bytes,
			reinterpret_cast<uint8_t **>(&ctrl));
		if (rc != 0)
			return rc;
		rc = build_name(name, "_state");
		if (rc != 0)
			return rc;
		rc = bpftime_rs_region_create(
			name, state_bytes,
			reinterpret_cast<uint8_t **>(&state));
		if (rc != 0)
			return rc;
		rc = bpftime_rs_ctrl_init(ctrl, 0);
		if (rc != 0)
			return rc;
		return bpftime_rs_state_init(state);
	}

	// Server: attach to a live session, creating it when absent. Existing
	// segments are never truncated, so live agents keep their mappings.
	int open_or_create(const char *shm_name) noexcept
	{
		int rc = store_prefix(shm_name);
		if (rc != 0)
			return rc;
		ctrl_writable = true;
		ctrl_bytes = bpftime_rs_ctrl_size();
		state_bytes = bpftime_rs_state_size();
		char name[BPFTIME_RS_SHM_NAME_CAP];
		if (build_name(name, "_ctrl") != 0)
			return -36;
		rc = bpftime_rs_region_map(
			name, ctrl_bytes, 1,
			reinterpret_cast<uint8_t **>(&ctrl));
		if (rc == -2) { // ENOENT: first holder creates both segments
			return create_fresh(shm_name);
		}
		if (rc != 0)
			return rc;
		if (build_name(name, "_state") != 0)
			return -36;
		rc = bpftime_rs_region_map(
			name, state_bytes, 1,
			reinterpret_cast<uint8_t **>(&state));
		if (rc != 0)
			return rc;
		rc = bpftime_rs_ctrl_check(ctrl);
		if (rc != 0)
			return rc;
		return bpftime_rs_state_check(state);
	}

	// Agent/client: ctrl is mapped PROT_READ so a corrupted agent's write
	// faults locally instead of corrupting shared handler metadata.
	int open_agent(const char *shm_name) noexcept
	{
		int rc = store_prefix(shm_name);
		if (rc != 0)
			return rc;
		ctrl_writable = false;
		ctrl_bytes = bpftime_rs_ctrl_size();
		state_bytes = bpftime_rs_state_size();
		char name[BPFTIME_RS_SHM_NAME_CAP];
		if (build_name(name, "_ctrl") != 0)
			return -36;
		rc = bpftime_rs_region_map(
			name, ctrl_bytes, 0,
			reinterpret_cast<uint8_t **>(&ctrl));
		if (rc != 0)
			return rc;
		if (build_name(name, "_state") != 0)
			return -36;
		rc = bpftime_rs_region_map(
			name, state_bytes, 1,
			reinterpret_cast<uint8_t **>(&state));
		if (rc != 0)
			return rc;
		rc = bpftime_rs_ctrl_check(ctrl);
		if (rc != 0)
			return rc;
		return bpftime_rs_state_check(state);
	}

	// munmap every mapping this process holds; never unlinks names.
	void close_mappings() noexcept
	{
		for (size_t i = 0; i < BPFTIME_RS_REGION_TABLE_SLOTS; ++i) {
			auto &slot = region_table.slots[i];
			if (slot.ptr != nullptr && slot.len != 0)
				bpftime_rs_region_unmap(slot.ptr, slot.len);
			slot.gen = 0;
			slot.ptr = nullptr;
			slot.len = 0;
		}
		if (ctrl != nullptr) {
			bpftime_rs_region_unmap(
				reinterpret_cast<uint8_t *>(ctrl), ctrl_bytes);
			ctrl = nullptr;
		}
		if (state != nullptr) {
			bpftime_rs_region_unmap(
				reinterpret_cast<uint8_t *>(state),
				state_bytes);
			state = nullptr;
		}
	}

	// Remove the ctrl/state names of a prefix from /dev/shm. ENOENT is
	// already treated as success by the Rust core.
	static int unlink_prefix(const char *shm_name) noexcept
	{
		char pfx[BPFTIME_RS_SHM_NAME_CAP];
		char name[BPFTIME_RS_SHM_NAME_CAP];
		if (store_prefix_into(shm_name, pfx) != 0)
			return -36;
		if (bpftime_rs_build_segment_name(
			    reinterpret_cast<uint8_t *>(name), pfx,
			    "_ctrl") < 0)
			return -36;
		int rc = bpftime_rs_region_unlink(name);
		if (rc != 0)
			return rc;
		if (bpftime_rs_build_segment_name(
			    reinterpret_cast<uint8_t *>(name), pfx,
			    "_state") < 0)
			return -36;
		return bpftime_rs_region_unlink(name);
	}

	bool ready() const noexcept
	{
		return ctrl != nullptr && state != nullptr;
	}
	bool ctrl_is_writable() const noexcept { return ctrl_writable; }

	bpftime_rs_ctrl_segment *ctrl_base() noexcept { return ctrl; }
	const bpftime_rs_ctrl_segment *ctrl_base() const noexcept
	{
		return ctrl;
	}
	bpftime_rs_state_segment *state_base() noexcept { return state; }
	bpftime_rs_region_table *regions() noexcept { return &region_table; }

	// --- lock-free PID bookkeeping (Rust-owned state segment) ---

	bool agent_pid_insert(int pid) noexcept
	{
		return bpftime_rs_pid_insert(
			       bpftime_rs_state_agent_pid_ptr(state),
			       BPFTIME_RS_AGENT_PID_CAP, pid) != 0;
	}
	bool agent_pid_remove(int pid) noexcept
	{
		return bpftime_rs_pid_remove(
			       bpftime_rs_state_agent_pid_ptr(state),
			       BPFTIME_RS_AGENT_PID_CAP, pid) != 0;
	}
	bool server_pid_insert(int pid) noexcept
	{
		return bpftime_rs_pid_insert(
			       bpftime_rs_state_server_pid_ptr(state),
			       BPFTIME_RS_SERVER_PID_CAP, pid) != 0;
	}
	bool server_pid_remove(int pid) noexcept
	{
		return bpftime_rs_pid_remove(
			       bpftime_rs_state_server_pid_ptr(state),
			       BPFTIME_RS_SERVER_PID_CAP, pid) != 0;
	}



	void agent_pid_iterate(std::function<void(int)> &&cb)
	{
		bpftime_rs_pid_iterate(
			bpftime_rs_state_agent_pid_ptr(state),
			BPFTIME_RS_AGENT_PID_CAP, bpftime_rs_pid_trampoline, &cb);
	}
	void server_pid_iterate(std::function<void(int)> &&cb)
	{
		bpftime_rs_pid_iterate(
			bpftime_rs_state_server_pid_ptr(state),
			BPFTIME_RS_SERVER_PID_CAP, bpftime_rs_pid_trampoline, &cb);
	}

	// --- monotonic generation / epoch ---

	uint64_t bump_region_gen() noexcept
	{
		return bpftime_rs_state_bump_gen(state);
	}
	uint64_t read_region_gen() const noexcept
	{
		return bpftime_rs_state_read_gen(state);
	}
	uint64_t bump_epoch() noexcept
	{
		return bpftime_rs_state_bump_epoch(state);
	}
	uint64_t read_epoch() const noexcept
	{
		return bpftime_rs_state_read_epoch(state);
	}

	// --- flat ctrl handler slots ---

	int publish_slot(uint32_t idx, uint32_t kind, int32_t type_id,
			 uint32_t flags, uint32_t key_size,
			 uint32_t value_size, uint64_t max_entries,
			 uint64_t object_gen, uint64_t object_bytes,
			 const char *name) noexcept
	{
		return bpftime_rs_ctrl_slot_set(
			ctrl, idx, kind, type_id, flags, key_size, value_size,
			max_entries, object_gen, object_bytes, name);
	}
	int clear_slot(uint32_t idx) noexcept
	{
		return bpftime_rs_ctrl_slot_clear(ctrl, idx);
	}
	uint32_t read_slot(uint32_t idx,
			   bpftime_rs_ctrl_slot_view *out) const noexcept
	{
		return bpftime_rs_ctrl_slot_get(ctrl, idx, out);
	}
	int find_empty_slot() const noexcept
	{
		return bpftime_rs_ctrl_find_empty(ctrl);
	}
	bool slot_allocated(uint32_t idx) const noexcept
	{
		return bpftime_rs_ctrl_is_allocated(ctrl, idx) != 0;
	}

	// --- robust vCPU mutex placement area (mutex header untouched) ---

	void *vcpu_storage() noexcept
	{
		return bpftime_rs_state_vcpu_ptr(state);
	}
	bool vcpu_ready() const noexcept
	{
		return bpftime_rs_state_vcpu_ready(state) != 0;
	}
	void mark_vcpu_ready() noexcept
	{
		bpftime_rs_state_mark_vcpu_ready(state);
	}

	// --- per-object exact-size segments, pre-mapped with zero hot-path
	// syscalls (cold path only) ---

	int premap_object(size_t slot, uint64_t gen, size_t bytes,
			  bool writable) noexcept
	{
		char name[BPFTIME_RS_SHM_NAME_CAP];
		if (bpftime_rs_build_object_name(
			    reinterpret_cast<uint8_t *>(name), prefix,
			    gen) < 0)
			return -36;
		uint8_t *ptr = nullptr;
		int rc = bpftime_rs_region_map(name, bytes, writable ? 1 : 0,
					       &ptr);
		if (rc != 0)
			return rc;
		return bpftime_rs_region_table_insert(&region_table, slot,
						       gen, ptr, bytes);
	}

	int create_object(size_t slot, uint64_t gen, size_t bytes) noexcept
	{
		char name[BPFTIME_RS_SHM_NAME_CAP];
		if (bpftime_rs_build_object_name(
			    reinterpret_cast<uint8_t *>(name), prefix,
			    gen) < 0)
			return -36;
		uint8_t *ptr = nullptr;
		int rc = bpftime_rs_region_create(name, bytes, &ptr);
		if (rc != 0)
			return rc;
		return bpftime_rs_region_table_insert(&region_table, slot,
						       gen, ptr, bytes);
	}

	void *object_ptr(size_t slot, uint64_t gen) const noexcept
	{
		return bpftime_rs_region_table_get(&region_table, slot, gen);
	}

    private:
	int store_prefix(const char *shm_name) noexcept
	{
		return store_prefix_into(shm_name, prefix);
	}

	static int store_prefix_into(const char *shm_name,
				     char *out) noexcept
	{
		if (shm_name == nullptr)
			return -22;
		size_t n = 0;
		while (n < BPFTIME_RS_SHM_NAME_CAP - 1 &&
		       shm_name[n] != 0) {
			out[n] = shm_name[n];
			++n;
		}
		if (shm_name[n] != 0)
			return -36;
		out[n] = 0;
		return 0;
	}

	int build_name(char *out, const char *suffix) const noexcept
	{
		int rc = bpftime_rs_build_segment_name(
			reinterpret_cast<uint8_t *>(out), prefix, suffix);
		return rc < 0 ? rc : 0;
	}

	char prefix[BPFTIME_RS_SHM_NAME_CAP];
	bpftime_rs_ctrl_segment *ctrl = nullptr;
	bpftime_rs_state_segment *state = nullptr;
	bool ctrl_writable = false;
	size_t ctrl_bytes = 0;
	size_t state_bytes = 0;
	bpftime_rs_region_table region_table;
};

} // namespace bpftime

#endif // BPFTIME_FLAT_SHM_HPP
