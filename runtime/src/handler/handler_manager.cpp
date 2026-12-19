/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include "bpftime_runtime_rs.h"
#include "handler/link_handler.hpp"
#include "handler/map_handler.hpp"
#include "handler/perf_event_handler.hpp"
#include "handler/prog_handler.hpp"
#include "spdlog/spdlog.h"
#include <boost/interprocess/exceptions.hpp>
#include <cerrno>
#include <handler/handler_manager.hpp>
#include <variant>
#include <algorithm>
namespace bpftime
{
namespace {
// Process-local writable mapping of <prefix>_ctrl. The handler_manager itself
// lives in Boost SHM and cannot carry a raw pointer, so publication goes
// through this fixed BSS slot; null means "no flat ctrl bound" (unit tests
// that construct a bare manager), in which case publication is skipped.
::bpftime_rs_ctrl_segment *g_process_flat_ctrl = nullptr;

void publish_flat_slot(int fd, const handler_variant &handler) noexcept
{
	if (g_process_flat_ctrl == nullptr || fd < 0)
		return;
	const auto idx = static_cast<uint32_t>(fd);
	if (const auto *h = std::get_if<bpf_map_handler>(&handler)) {
		(void)bpftime_rs_ctrl_slot_set(
			g_process_flat_ctrl, idx, BPFTIME_RS_KIND_MAP,
			static_cast<int32_t>(h->attr.type),
			static_cast<uint32_t>(h->attr.flags), h->attr.key_size,
			h->attr.value_size, h->attr.max_ents, 0, 0,
			h->name);
	} else if (const auto *h =
			   std::get_if<bpf_prog_handler>(&handler)) {
		(void)bpftime_rs_ctrl_slot_set(
			g_process_flat_ctrl, idx, BPFTIME_RS_KIND_PROG,
			static_cast<int32_t>(h->type), 0, 0, 0, 0, 0, 0,
			h->name);
	} else if (const auto *h =
			   std::get_if<bpf_link_handler>(&handler)) {
		(void)bpftime_rs_ctrl_slot_set(
			g_process_flat_ctrl, idx, BPFTIME_RS_KIND_LINK,
			static_cast<int32_t>(h->args.attach_type), 0, 0, 0, 0,
			0, 0, "");
	} else if (const auto *h =
			   std::get_if<bpf_perf_event_handler>(&handler)) {
		(void)bpftime_rs_ctrl_slot_set(
			g_process_flat_ctrl, idx, BPFTIME_RS_KIND_PERF,
			static_cast<int32_t>(h->type), 0, 0, 0, 0, 0, 0, "");
	}
}

void clear_flat_slot(int fd) noexcept
{
	if (g_process_flat_ctrl != nullptr && fd >= 0)
		(void)bpftime_rs_ctrl_slot_clear(g_process_flat_ctrl,
						 static_cast<uint32_t>(fd));
}
} // namespace

void bind_process_flat_ctrl(::bpftime_rs_ctrl_segment *ctrl) noexcept
{
	g_process_flat_ctrl = ctrl;
}

void clear_process_flat_ctrl() noexcept
{
	g_process_flat_ctrl = nullptr;
}
handler_manager::handler_manager(managed_shared_memory &mem,
				 size_t max_fd_count)
	: handlers(max_fd_count,
		   handler_variant_allocator(mem.get_segment_manager()))
{
}

handler_manager::~handler_manager()
{
	for (std::size_t i = 0; i < handlers.size(); i++) {
		SPDLOG_TRACE(
			"Handler at {} is not destroyed, but handler_manager is being destroyed",
			i);
	}
}

const handler_variant &handler_manager::get_handler(int fd) const
{
	static const handler_variant oob_handler = unused_handler{};
	if (fd < 0 || (std::size_t)fd >= handlers.size()) return oob_handler;
	return handlers[fd];
}

const handler_variant &handler_manager::operator[](int idx) const
{
	static const handler_variant oob_handler = unused_handler{};
	if (idx < 0 || (std::size_t)idx >= handlers.size()) return oob_handler;
	return handlers[idx];
}
std::size_t handler_manager::size() const
{
	return handlers.size();
}

int handler_manager::set_handler_at_empty_slot(handler_variant &&handler,
					       managed_shared_memory &memory)
{
	int id = find_minimal_unused_idx();
	if (id < 0) {
		SPDLOG_ERROR("Unable to find empty slot");
		return id;
	}
	return set_handler(id, std::move(handler), memory);
}
int handler_manager::set_handler(int fd, handler_variant &&handler,
				 managed_shared_memory &memory)
{
	if (fd < 0 || (std::size_t)fd >= handlers.size()) {
		SPDLOG_ERROR("set_handler: fd {} out of range [0, {})", fd, handlers.size());
		return -ENOSPC;
	}
	if (is_allocated(fd)) {
		SPDLOG_ERROR("set_handler failed for fd {} aleady exists", fd);
		return -EEXIST;
	}
	if (std::holds_alternative<unused_handler>(handler)) {
		SPDLOG_ERROR(
			"Unable to set a handler to unused_handler with set_handler, please use clear_id_at");
		return -ENOTSUP;
	}
	SPDLOG_DEBUG("Handler at fd {} set to type {}", fd, handler.index());
	handlers[fd] = std::move(handler);
	if (auto *map_handler =
		    std::get_if<bpf_map_handler>(&handlers[fd])) {
		if (!map_handler->has_map_impl()) {
			int init_rc;
			try {
				init_rc = map_handler->map_init(memory);
			} catch (const boost::interprocess::bad_alloc &) {
				clear_id_at(fd, memory);
				throw;
			}
			if (init_rc != 0) {
				// map_init rejected the configuration (e.g. bad
				// map-in-map value_size). Roll back the slot so the
				// failed fd is not left as an empty handler that later
				// lookups would dereference.
				SPDLOG_ERROR("map_init failed for fd {}: {}", fd,
					     init_rc);
				clear_id_at(fd, memory);
				return init_rc;
			}
		}
	}
	// Publish the immutable flat metadata copy into <prefix>_ctrl so
	// PROT_READ agent mappings can read it without touching Boost SHM.
	publish_flat_slot(fd, handlers[fd]);
	return fd;
}

bool handler_manager::is_allocated(int fd) const
{
	if (fd < 0 || (std::size_t)fd >= handlers.size()) {
		return false;
	}
	return !std::holds_alternative<unused_handler>(handlers[fd]);
}

void handler_manager::clear_id_at(int fd, managed_shared_memory &memory)
{
	if (fd < 0 || (std::size_t)fd >= handlers.size()) {
		return;
	}
	if (auto *map_handler =
		    std::get_if<bpf_map_handler>(&handlers[fd])) {
		map_handler->map_free(memory);
	} else if (auto *perf =
		   std::get_if<bpf_perf_event_handler>(&handlers[fd])) {
		if (auto *kp = std::get_if<kprobe_perf_event_data>(&perf->data))
			release_long_name(kp->long_name_idx);
		else if (auto *cd = std::get_if<custom_perf_event_data>(
				 &perf->data))
			release_long_name(cd->long_name_idx);
		// Clean attached programs..
		SPDLOG_DEBUG("Destroying perf event handler {}", fd);
		for (size_t i = 0; i < handlers.size(); i++) {
			auto &handler = handlers[i];
			if (auto *link_handler =
				    std::get_if<bpf_link_handler>(&handler)) {
				if (link_handler->attach_target_id == fd) {
					SPDLOG_DEBUG(
						"Remove link handler with id {}, prog id {}, due to the removal of perf event {}",
						i, link_handler->prog_id, fd);
					clear_id_at(i, memory);
				}
			}
		}
	} else if (std::holds_alternative<bpf_prog_handler>(handlers[fd])) {
		SPDLOG_DEBUG("Destroying prog ehandler {}", fd);
		for (size_t i = 0; i < handlers.size(); i++) {
			auto &handler = handlers[i];
			if (auto *link_handler =
				    std::get_if<bpf_link_handler>(&handler)) {
				if (link_handler->prog_id == fd) {
					SPDLOG_DEBUG(
						"Remove link handler with id {}, perf event id {}, due to the removal of perf event {}",
						i,
						link_handler->attach_target_id,
						fd);
					clear_id_at(i, memory);
				}
			}
		}
	} else if (auto *link_handler =
			   std::get_if<bpf_link_handler>(&handlers[fd])) {
		auto target_fd = link_handler->attach_target_id;
		handlers[fd] = unused_handler();
		clear_flat_slot(fd);
		SPDLOG_DEBUG("Destroying link handler {}, cascading to perf event {}", fd, target_fd);
		clear_id_at(target_fd, memory);
		return;
	}
	handlers[fd] = unused_handler();
	clear_flat_slot(fd);
}

int handler_manager::find_minimal_unused_idx() const
{
	for (std::size_t i = 0; i < handlers.size(); i++) {
		if (!is_allocated(i)) {
			return i;
		}
	}
	return -1;
}

void handler_manager::clear_all(managed_shared_memory &memory)
{
	for (std::size_t i = 0; i < handlers.size(); i++) {
		if (is_allocated(i)) {
			clear_id_at(i, memory);
		}
	}
}

} // namespace bpftime
