/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _HANDLER_MANAGER_HPP
#define _HANDLER_MANAGER_HPP
#include "bpftime_config.hpp"
#include "bpftime_shm_safe.hpp"
#include "spdlog/spdlog.h"
#include <boost/interprocess/offset_ptr.hpp>
extern "C" {
void bpftime_rs_handler_table_init(void *table, uint32_t capacity) noexcept;
int32_t bpftime_rs_handler_table_is_allocated(const void *table, uint32_t capacity, int32_t fd) noexcept;
int32_t bpftime_rs_handler_table_find_free(const void *table, uint32_t capacity) noexcept;
int32_t bpftime_rs_handler_table_reserve(void *table, uint32_t capacity, int32_t fd) noexcept;
void bpftime_rs_handler_table_publish(void *table, uint32_t capacity, int32_t fd) noexcept;
void bpftime_rs_handler_table_clear(void *table, uint32_t capacity, int32_t fd) noexcept;
}
#include <bpftime_shm.hpp>
#include <handler/link_handler.hpp>
#include <handler/map_handler.hpp>
#include <handler/perf_event_handler.hpp>
#include <handler/prog_handler.hpp>

namespace bpftime
{
using managed_shared_memory = boost::interprocess::managed_shared_memory;
struct unused_handler {};
using boost::interprocess::allocator;
using boost::interprocess::vector;
constexpr const char *DEFAULT_GLOBAL_SHM_NAME = "bpftime_maps_shm";
constexpr const char *DEFAULT_GLOBAL_HANDLER_NAME = "bpftime_handler";
constexpr const char *DEFAULT_AGENT_CONFIG_NAME = "bpftime_runtime_config_v2";
// The "_v2" suffix marks the lock-free atomic slot layout. A segment left
// behind by the previous boost::interprocess::set build stores different
// objects under the old names, so the v2 names resolve to null and PID
// bookkeeping fails open instead of interpreting foreign memory as slots.
constexpr const char *DEFAULT_ALIVE_AGENT_PIDS_NAME = "bpftime_alive_agent_pids_v2";
constexpr const char *DEFAULT_ALIVE_SYSCALL_SERVER_PIDS_NAME = "bpftime_alive_syscall_server_pids_v2";
inline const char *get_global_shm_name() { return static_cast<const bpftime::agent_bootstrap_config *>(
			bpftime_runtime_rs_bootstrap_get())->global_shm_name; }
struct shm_remove {
	shm_remove() : shm_remove(get_global_shm_name()) {}
	explicit shm_remove(const char *name) { boost::interprocess::shared_memory_object::remove(name); }
	~shm_remove() { SPDLOG_INFO("Destroy shm {}", get_global_shm_name()); boost::interprocess::shared_memory_object::remove(get_global_shm_name()); }
};
using handler_variant = std::variant<unused_handler, bpf_map_handler, bpf_link_handler,
				     bpf_prog_handler, bpf_perf_event_handler>;
static_assert(shm_safe_type<handler_variant>);
// Architecture-neutral footprint guard: the default 6144-slot handler table
// must fit the smallest 2 MiB test segment with headroom on every arch. The
// exact per-slot size differs by target alignment (216 on x86_64), so the
// budget, not a per-arch byte count, is pinned.
static_assert(sizeof(handler_variant) * DEFAULT_MAX_FD_COUNT <= 2u * 1024 * 1024);
using handler_variant_vector = vector<handler_variant, allocator<handler_variant, managed_shared_memory::segment_manager>>;
// One spill cell. State under atomic_ref: 0 free, 1 claimed (writer may have
// died while filling), 2 ready to read. A killed writer leaks one cell, never
// serves stale contents; no pointer or heap state enters shared memory.
struct long_name_slot { uint32_t state = 0; char data[BPFTIME_LONG_NAME_LEN] = {}; };
// bpf map/prog/link/perf-event fd registry in shared memory. Payloads and the
// long-name pool stay inline; slot occupancy is a flat no_std Rust byte table
// (bpftime_rs_handler_table_*) reached through an offset_ptr, so no raw
// pointer or heap state enters shared memory.
class handler_manager {
    public:
	handler_manager(managed_shared_memory &mem, size_t n)
		: handlers(n, handler_variant_vector::allocator_type(mem.get_segment_manager())) {
		table = static_cast<uint8_t *>(mem.get_segment_manager()->allocate(n));
		bpftime_rs_handler_table_init(table.get(), static_cast<uint32_t>(n));
	}
	~handler_manager() { for (size_t i = 0; i < handlers.size(); i++)
			SPDLOG_TRACE("Handler at {} is not destroyed, but handler_manager is being destroyed", i);
		if (table) handlers.get_stored_allocator().get_segment_manager()->deallocate(table.get()); }
	const handler_variant &get_handler(int fd) const {
		static const handler_variant oob = unused_handler{};
		return (fd < 0 || static_cast<size_t>(fd) >= handlers.size()) ? oob : handlers[fd];
	}
	const handler_variant &operator[](int idx) const { return get_handler(idx); }
	std::size_t size() const { return handlers.size(); }
	int set_handler_at_empty_slot(handler_variant &&handler, managed_shared_memory &memory) {
		int id = bpftime_rs_handler_table_find_free(table.get(), capacity());
		if (id < 0) { SPDLOG_ERROR("Unable to find empty slot"); return id; }
		return set_handler(id, std::move(handler), memory);
	}
	int set_handler(int fd, handler_variant &&handler, managed_shared_memory &memory) {
		if (fd < 0 || static_cast<size_t>(fd) >= handlers.size()) { SPDLOG_ERROR("set_handler: fd {} out of range [0, {})", fd, handlers.size()); return -ENOSPC; }
		if (std::holds_alternative<unused_handler>(handler)) { SPDLOG_ERROR("Unable to set a handler to unused_handler with set_handler, please use clear_id_at"); return -ENOTSUP; }
		// Atomically reserve (0 -> 1) before touching handlers[fd], so a losing
		// writer never overwrites or tears down another writer's slot, and
		// readers still see the slot as unallocated until publish (2).
		if (int rc = bpftime_rs_handler_table_reserve(table.get(), capacity(), fd); rc < 0) {
			if (rc == -EEXIST) SPDLOG_ERROR("set_handler failed for fd {} aleady exists", fd);
			return rc;
		}
		SPDLOG_DEBUG("Handler at fd {} set to type {}", fd, handler.index());
		handlers[fd] = std::move(handler);
		if (auto *m = std::get_if<bpf_map_handler>(&handlers[fd]); m && !m->has_map_impl()) {
			int rc;
			try { rc = m->map_init(memory); }
			catch (const boost::interprocess::bad_alloc &) { handlers[fd] = unused_handler(); bpftime_rs_handler_table_clear(table.get(), capacity(), fd); throw; }
			if (rc != 0) {
				SPDLOG_ERROR("map_init failed for fd {}: {}", fd, rc);
				handlers[fd] = unused_handler();
				bpftime_rs_handler_table_clear(table.get(), capacity(), fd);
				return rc;
			}
		}
		bpftime_rs_handler_table_publish(table.get(), capacity(), fd);
		return fd;
	}
	bool is_allocated(int fd) const { return bpftime_rs_handler_table_is_allocated(table.get(), capacity(), fd) != 0; }
	void clear_id_at(int fd, managed_shared_memory &memory) {
		if (fd < 0 || static_cast<size_t>(fd) >= handlers.size()) return;
		bool cascade = false, by_target = false;
		if (auto *m = std::get_if<bpf_map_handler>(&handlers[fd])) {
			m->map_free(memory);
		} else if (auto *perf = std::get_if<bpf_perf_event_handler>(&handlers[fd])) {
			if (auto *kp = std::get_if<kprobe_perf_event_data>(&perf->data))
				release_long_name(kp->long_name_idx);
			else if (auto *cd = std::get_if<custom_perf_event_data>(&perf->data))
				release_long_name(cd->long_name_idx);
			SPDLOG_DEBUG("Destroying perf event handler {}", fd);
			cascade = by_target = true;
		} else if (std::holds_alternative<bpf_prog_handler>(handlers[fd])) {
			SPDLOG_DEBUG("Destroying prog ehandler {}", fd);
			cascade = true;
		} else if (auto *link = std::get_if<bpf_link_handler>(&handlers[fd])) {
			int target = link->attach_target_id;
			release_slot(fd);
			SPDLOG_DEBUG("Destroying link handler {}, cascading to perf event {}", fd, target);
			clear_id_at(target, memory);
			return;
		}
		if (cascade) // Reap links by attach_target_id (perf) or prog_id (program).
			for (size_t i = 0; i < handlers.size(); i++)
				if (auto *l = std::get_if<bpf_link_handler>(&handlers[i]);
				    l && (by_target ? l->attach_target_id == fd : l->prog_id == fd))
					clear_id_at(static_cast<int>(i), memory);
		release_slot(fd);
	}
	void clear_all(managed_shared_memory &memory) {
		for (size_t i = 0; i < handlers.size(); i++)
			if (is_allocated(static_cast<int>(i))) clear_id_at(static_cast<int>(i), memory);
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
	handler_manager(const handler_manager &) = delete;
	handler_manager(handler_manager &&) noexcept = default;
	handler_manager &operator=(const handler_manager &) = delete;
	handler_manager &operator=(handler_manager &&) noexcept = default;
	// Extra marker: the Rust occupancy table joined the layout, so a
	// previous-build segment fails this check and fails open, not reinterprets.
	static constexpr uint64_t shm_abi_version = 0x6270667400000000ULL ^ (sizeof(handler_variant) << 16) ^
		sizeof(long_name_slot) ^ sizeof(handler_variant_vector) ^ 0x52535431ULL;
	bool abi_valid() const noexcept { return abi_version == shm_abi_version; }
    private:
	friend class shm_json_import;
	uint32_t capacity() const { return static_cast<uint32_t>(handlers.size()); }
	void release_slot(int fd) noexcept {
		bpftime_rs_handler_table_clear(table.get(), capacity(), fd);
		handlers[fd] = unused_handler();
	}
	// JSON import rollback: staged maps already ran map_init, so free and clear.
	void import_rollback(int fd, managed_shared_memory &memory) {
		if (auto *m = std::get_if<bpf_map_handler>(&handlers[fd])) m->map_free(memory);
		release_slot(fd);
	}
	uint64_t abi_version = shm_abi_version;
	handler_variant_vector handlers;
	long_name_slot long_name_slots[BPFTIME_LONG_NAME_SLOTS] = {};
	boost::interprocess::offset_ptr<uint8_t> table;
};
static_assert(shm_safe_type<handler_manager>);
} // namespace bpftime
#endif
