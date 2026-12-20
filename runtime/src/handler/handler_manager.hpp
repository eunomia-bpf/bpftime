/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _HANDLER_MANAGER_HPP
#define _HANDLER_MANAGER_HPP
#include "bpftime_config.hpp"
#include "bpftime_shm_safe.hpp"
#include "bpftime_logger.hpp"
#include <algorithm>
#include <bpftime_runtime_rs.h>
#include <bpftime_shm.hpp>
#include <handler/link_handler.hpp>
#include <handler/map_handler.hpp>
#include <handler/perf_event_handler.hpp>
#include <handler/prog_handler.hpp>

// Existing process identity refreshed by the runtime after fork.
extern "C" pid_t bpftime_cached_tgid;

namespace bpftime
{
struct unused_handler {};
constexpr const char *DEFAULT_GLOBAL_SHM_NAME = "bpftime_maps_shm";
constexpr const char *DEFAULT_GLOBAL_HANDLER_NAME = "bpftime_handler_v2";
constexpr const char *DEFAULT_AGENT_CONFIG_NAME = "bpftime_runtime_config_v2";
// The "_v2" suffix marks the lock-free atomic slot layout. A segment left
// behind by the previous tree-based build stores different
// objects under the old names, so the v2 names resolve to null and PID
// bookkeeping fails open instead of interpreting foreign memory as slots.
constexpr const char *DEFAULT_ALIVE_AGENT_PIDS_NAME = "bpftime_alive_agent_pids_v2";
constexpr const char *DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME = "bpftime_alive_syscall_server_pids_v2";
inline const char *get_global_shm_name()
{
	return get_agent_bootstrap_config().global_shm_name;
}
using handler_variant = std::variant<unused_handler, bpf_map_handler, bpf_link_handler,
				     bpf_prog_handler, bpf_perf_event_handler>;
static_assert(shm_safe_type<handler_variant>);
// Architecture-neutral footprint guard: the default 6144-slot handler table
// must fit the smallest 2 MiB test segment with headroom on every arch. The
// exact per-slot size differs by target alignment (216 on x86_64), so the
// budget, not a per-arch byte count, is pinned.
static_assert(sizeof(handler_variant) * DEFAULT_MAX_FD_COUNT <=
	      2u * 1024 * 1024);
// One spill cell. State under atomic_ref: 0 free, 1 claimed (writer may have
// died while filling), 2 ready to read. A killed writer leaks one cell, never
// serves stale contents; no pointer or heap state enters shared memory.
struct long_name_slot { uint32_t state = 0; char data[BPFTIME_LONG_NAME_LEN] = {}; };
// bpf map/prog/link/perf-event fd registry in shared memory. Payloads and the
// long-name pool stay inline; slot occupancy is a flat atomic word table
// (bpftime_rs_handler_table_*) addressed by a relative offset, so no raw
// pointer or heap state enters shared memory.
class handler_manager {
    public:
	handler_manager(managed_shared_memory &mem, size_t n)
		: handlers(n, mem.get_segment_manager()),
		  table(n, mem.get_segment_manager())
	{
	}
	const handler_variant *lookup(int fd) const
	{
		return size_t(fd) < size() ? &handlers[fd] : nullptr;
	}
	const handler_variant &get_handler(int fd) const
	{
		static const handler_variant oob = unused_handler{};
		auto *h = lookup(fd);
		return h ? *h : oob;
	}
	const handler_variant &operator[](int idx) const { return get_handler(idx); }
	std::size_t size() const { return handlers.size(); }
	int set_handler_at_empty_slot(handler_variant &&handler, managed_shared_memory &memory) {
		int id = bpftime_rs_handler_table_find_free(table.get(), capacity());
		if (id < 0) {
			BPFTIME_LOG_ERROR("Unable to find empty slot");
			return id;
		}
		return set_handler(id, std::move(handler), memory);
	}
	int set_handler(int fd, handler_variant &&handler, managed_shared_memory &memory,
			bool replace_live = false) {
		if (size_t(fd) >= size())
			return -ENOSPC;
		if (std::holds_alternative<unused_handler>(handler)) {
			BPFTIME_LOG_ERROR("Cannot install an unused handler");
			return -ENOTSUP;
		}
		const bool replacing = replace_live && claim_live(fd);
		if (replacing) {
			clear_payload(fd, memory);
			handlers[fd] = unused_handler();
		}
		auto *slots = table.get();
		const auto ticket = bpftime_rs_handler_table_prepare(
			slots, capacity(), fd, replacing);
		if (!ticket) {
			BPFTIME_LOG_ERROR("Cannot reserve fd {}: {}", fd, -EEXIST);
			return -EEXIST;
		}
		BPFTIME_LOG_DEBUG("Handler at fd {} set to type {}", fd, handler.index());
		const bool event = std::holds_alternative<bpf_perf_event_handler>(handler);

		// A reset may revoke preparation during map_init. Keep the
		// payload private until we can prove this ticket still owns fd.
		auto *map = std::get_if<bpf_map_handler>(&handler);
		bool installed = false;
		auto install = [&] {
			if (!bpftime_rs_handler_table_finish(
				    slots, capacity(), fd, ticket, true))
				return false;
			handlers[fd] = std::move(handler);
			map = std::get_if<bpf_map_handler>(&handlers[fd]);
			installed = true;
			return true;
		};
		auto rollback = [&] {
			if (map)
				map->map_free(memory);
			if (installed)
				release_slot(fd);
			else
				bpftime_rs_handler_table_finish(
					slots, capacity(), fd, ticket, false);
		};
		if (map && !map->has_map_impl()) {
#ifdef BPFTIME_ENABLE_CUDA_ATTACH
			// Device allocation resolves its handler by fd.
			if (bpftime_rs_map_is_gpu(int(map->type)) && !install())
				return -EBUSY;
#endif
			int rc;
			try {
				rc = map->map_init(memory);
			} catch (...) {
				rollback();
				throw;
			}
			if (rc != 0) {
				BPFTIME_LOG_ERROR("map_init failed for fd {}: {}", fd, rc);
				rollback();
				return rc;
			}
		}
		if (!installed && !install()) {
			rollback();
			return -EBUSY;
		}
		// Once installed, reset owns cleanup if it wins against publish.
		if (!bpftime_rs_handler_table_installed(slots, capacity(), fd) ||
		    !bpftime_rs_handler_table_publish(slots, capacity(), fd, ticket))
			return event ? -ECANCELED : -EBUSY;
		return fd;
	}
	bool is_allocated(int fd) const { return bpftime_rs_handler_table_is_allocated(table.get(), capacity(), fd) != 0; }
	bool is_free(int fd) const noexcept
	{
		return bpftime_rs_handler_table_is_free(table.get(), capacity(),
							fd);
	}
	const uint32_t *occupancy() const noexcept
	{
		return table.get();
	}
	int next_live(int start = 0) const noexcept
	{
		return bpftime_rs_handler_table_next_live(table.get(),
							  capacity(), start);
	}
	void clear_id_at(int fd, managed_shared_memory &memory,
			 void (*release_link)(int) = nullptr) {
		if (!claim_live(fd))
			return;
		clear_payload(fd, memory, release_link);
		release_slot(fd);
	}

    private:
	bool claim_live(int fd) noexcept
	{
		return bpftime_rs_handler_table_claim_live(table.get(), capacity(), fd);
	}
	void clear_payload(int fd, managed_shared_memory &memory,
			   void (*release_link)(int) = nullptr)
	{
		bool cascade = false, by_target = false;
		if (auto *m = std::get_if<bpf_map_handler>(&handlers[fd])) {
			m->map_free(memory);
		} else if (auto *perf = std::get_if<bpf_perf_event_handler>(&handlers[fd])) {
			release_event_name(*perf);
			BPFTIME_LOG_DEBUG("Destroying perf event handler {}", fd);
			cascade = by_target = true;
		} else if (std::holds_alternative<bpf_prog_handler>(handlers[fd])) {
			BPFTIME_LOG_DEBUG("Destroying prog handler {}", fd);
			cascade = true;
		} else if (auto *link = std::get_if<bpf_link_handler>(
				   &handlers[fd])) {
			int target = link->attach_target_id;
			BPFTIME_LOG_DEBUG("Destroying link handler {}, cascading to perf event {}", fd, target);
			clear_id_at(target, memory, release_link);
			return;
		}
		if (cascade) // Reap links by attach_target_id (perf) or prog_id (program).
			for (int i = next_live(); i >= 0; i = next_live(i + 1)) {
				auto *l = std::get_if<bpf_link_handler>(&handlers[i]);
				if (!l || (by_target ? l->attach_target_id : l->prog_id) != fd ||
				    !claim_live(i))
					continue;
				const bool owned = l->ioctl_owner_pid != 0 &&
					l->ioctl_owner_pid == bpftime_cached_tgid;
				// Do not recurse back into a closing perf event.
				if (!by_target)
					clear_payload(i, memory, release_link);
				release_slot(i);
				// Explicit link fds still belong to their caller.
				if (owned && release_link)
					release_link(i);
			}
	}

    public:
	void clear_all(managed_shared_memory &memory)
	{
		for (int fd = 0; static_cast<size_t>(fd) < handlers.size(); ++fd) {
			if (bpftime_rs_handler_table_claim_reset(table.get(), capacity(), fd)) {
				clear_payload(fd, memory);
				release_slot(fd);
			}
		}
	}
	// Long-name spill pool; release returns a cell when its handler dies.
	int store_long_name(const char *src) noexcept {
		const std::size_t len = shm_name_length(src);
		if (len >= BPFTIME_LONG_NAME_LEN) return -ENAMETOOLONG;
		for (auto &slot : long_name_slots) {
			uint32_t expected = 0;
			if (!__atomic_compare_exchange_n(&slot.state, &expected, 1, false,
							  __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) continue;
			std::memcpy(slot.data, src, len + 1);
			__atomic_store_n(&slot.state, 2, __ATOMIC_RELEASE);
			return static_cast<int>(&slot - long_name_slots);
		}
		return -ENOSPC;
	}
	void release_long_name(int idx) noexcept {
		if (idx >= 0) // -1 is the inline-name no-op case.
			__atomic_store_n(&long_name_slots[idx].state, 0, __ATOMIC_RELEASE);
	}
	// Builtin load (not atomic_ref<const T>) so the const read also builds
	// with libc++; the acquire order matches store_long_name's release.
	const char *get_long_name(int idx) const noexcept {
		if (idx < 0 || static_cast<std::size_t>(idx) >= BPFTIME_LONG_NAME_SLOTS ||
		    __atomic_load_n(&long_name_slots[idx].state, __ATOMIC_ACQUIRE) != 2) return nullptr;
		return long_name_slots[idx].data;
	}
	const char *module_name(const uprobe_perf_event_data &u) const noexcept
	{
		return u.long_name_idx < 0 ? u._module_name :
					     get_long_name(u.long_name_idx);
	}
	// Reject older map and uprobe layouts even when the variant size is unchanged.
	static constexpr uint64_t shm_abi_version =
		0x6270667400000000ULL ^ (sizeof(handler_variant) << 16) ^
		sizeof(long_name_slot) ^ sizeof(shm_array<handler_variant>) ^
		0x52535435ULL; // RST5: generation-tagged handler slots
	bool abi_valid() const noexcept { return abi_version == shm_abi_version; }
    private:
	friend class shm_json_import;
	friend struct handler_manager_test;
	uint32_t capacity() const { return static_cast<uint32_t>(handlers.size()); }
	void release_event_name(const bpf_perf_event_handler &event) noexcept
	{
		const auto *data = &event.data;
		if (auto *u = std::get_if<uprobe_perf_event_data>(data))
			release_long_name(u->long_name_idx);
		else if (auto *k = std::get_if<kprobe_perf_event_data>(data))
			release_long_name(k->long_name_idx);
		else if (auto *c = std::get_if<custom_perf_event_data>(data))
			release_long_name(c->long_name_idx);
	}
	void release_slot(int fd) noexcept
	{
		handlers[fd] = unused_handler();
		bpftime_rs_handler_table_clear(table.get(), capacity(), fd);
	}
	// JSON import rollback: staged maps already ran map_init, so free and clear.
	void import_rollback(int fd, managed_shared_memory &memory) {
		if (!claim_live(fd))
			return;
		if (auto *m = std::get_if<bpf_map_handler>(&handlers[fd])) m->map_free(memory);
		release_slot(fd);
	}
	uint64_t abi_version = shm_abi_version;
	shm_array<handler_variant> handlers;
	long_name_slot long_name_slots[BPFTIME_LONG_NAME_SLOTS] = {};
	shm_array<uint32_t> table;
};
static_assert(shm_safe_type<handler_manager>);
} // namespace bpftime
#endif
