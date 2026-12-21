/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _PERF_EVENT_HANDLER
#define _PERF_EVENT_HANDLER
#include <bpftime_runtime_rs.h>
#include "bpftime_shm_safe.hpp"
#include <atomic>
#include <cstddef>
#include <cstdint>
#if __linux__
#include "linux/perf_event.h"
#endif
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include <variant>
#include <unistd.h>

namespace bpftime
{

struct perf_sample_raw {
	struct perf_event_header header;
	uint32_t size;
	char data[];
};

struct perf_sample_lost {
	struct perf_event_header header;
	uint64_t id;
	uint64_t lost;
	uint64_t sample_id;
};

struct software_perf_event_buffer {
	using segment_manager = managed_shared_memory::segment_manager;
	int pagesize;
	shm_offset_ptr<segment_manager> seg_mgr;
	PerfMapping mapping{ 1, 0 };

	software_perf_event_buffer(int page, segment_manager *manager)
		: pagesize(page), seg_mgr(manager)
	{
	}
	~software_perf_event_buffer()
	{
		if (mapping.offset != 1)
			seg_mgr->deallocate(data());
	}
	software_perf_event_buffer(const software_perf_event_buffer &) = delete;
	software_perf_event_buffer &
	operator=(const software_perf_event_buffer &) = delete;
	uint8_t *data() const
	{
		return reinterpret_cast<uint8_t *>(uintptr_t(&mapping) +
						   mapping.offset);
	}
	void *ensure_mmap_buffer(size_t bytes, int *err = nullptr,
				 const bpftime_shm_lock_t *lock = nullptr,
				 void *ready = nullptr)
	{
		static_assert(
			offsetof(perf_event_mmap_page, data_offset) == 1040 &&
			offsetof(perf_event_mmap_page, data_size) == 1048);
		return bpftime_rs_perf_mapping(&mapping, seg_mgr.get(),
					       pagesize, bytes, lock, ready,
					       err);
	}
	perf_event_mmap_page &get_header_ref() const
	{
		return *reinterpret_cast<perf_event_mmap_page *>(data());
	}
	size_t mmap_size() const
	{
		return mapping.len > size_t(pagesize) ? mapping.len - pagesize :
							0;
	}
};

struct software_perf_event_data {
	int cpu;
	int64_t config;
	int32_t sample_type;
	// Period in ns or frequency in Hz.
	uint64_t sample_period_or_freq = 0;
	bool is_freq = false;
	int target_pid = -1;
	int pagesize = getpagesize();
	software_perf_event_buffer consumer_buffer;
	// Once published, the mapping never moves.
	std::atomic<bool> buffer_ready{ false };
	// Contending producers increment this shared AtomicU64 lock-free.
	alignas(std::atomic<uint64_t>) mutable uint64_t lost_records = 0;
	// Serializes first allocation and producer appends.
	mutable robust_shm_recovering_mutex write_lock;
	software_perf_event_data(int cpu, int64_t config, int32_t sample_type,
				 managed_shared_memory &memory)
		: cpu(cpu), config(config), sample_type(sample_type),
		  consumer_buffer(pagesize, memory.get_segment_manager())
	{
	}
	void *ensure_mmap_buffer(size_t bytes, int *err = nullptr)
	{
		return consumer_buffer.ensure_mmap_buffer(
			bytes, err, &write_lock, &buffer_ready);
	}
	int output_data(const void *buf, size_t size)
	{
		auto capacity = mmap_size();
		if (int rc = bpftime_rs_perf_admit(size, capacity); rc <= 0)
			return rc;
		auto &h = consumer_buffer.get_header_ref();
		robust_shm_trylock_guard writer(write_lock, 128);
		return bpftime_rs_perf_ring_output(
			&h.data_head, &h.data_tail,
			consumer_buffer.data() + pagesize, capacity,
			&lost_records, writer.owns_lock(), buf, size);
	}
	size_t mmap_size() const
	{
		return buffer_ready.load(std::memory_order_acquire) ?
			       consumer_buffer.mmap_size() :
			       0;
	}
	bool has_data() const
	{
		if (!mmap_size())
			return false;
		auto &h = consumer_buffer.get_header_ref();
		return bpftime_rs_perf_ring_has_data(&h.data_head,
						     &h.data_tail);
	}
	uint64_t pending_lost_records() const noexcept
	{
		return std::atomic_ref(lost_records)
			.load(std::memory_order_relaxed);
	}
};

struct uprobe_perf_event_data {
	uint64_t offset;
	int pid;
	int32_t long_name_idx = -1;
	size_t ref_ctr_off;
	char _module_name[BPFTIME_MODULE_NAME_LEN];
};

struct kprobe_perf_event_data {
	// -1: inline func_name; otherwise a long-name pool slot.
	char func_name[BPFTIME_FUNC_NAME_LEN] = {};
	uint64_t addr;
	size_t ref_ctr_off;
	int32_t long_name_idx = -1;
};
struct tracepoint_perf_event_data {
	int pid;
	int32_t tracepoint_id = -1;
};

struct custom_perf_event_data {
	// Same inline/pool split as kprobe_perf_event_data.
	char attach_argument[BPFTIME_ATTACH_ARG_LEN] = {};
	int32_t long_name_idx = -1;
};

using software_events = shm_array<software_perf_event_data>;
using perf_event_data_variant =
	std::variant<uprobe_perf_event_data, tracepoint_perf_event_data,
		     software_events, custom_perf_event_data,
		     kprobe_perf_event_data>;

struct bpf_perf_event_handler {
	int type;
	mutable bool enabled = false;
	bool is_enabled() const noexcept
	{
		return std::atomic_ref(enabled).load(std::memory_order_acquire);
	}
	int enable(bool value = true) const noexcept
	{
		return bpftime_rs_perf_set_enabled(&enabled, value);
	}

	perf_event_data_variant data;
	software_perf_event_data *try_get_software_perf_data() const
	{
		auto *events = std::get_if<software_events>(&data);
		return events ? events->get() : nullptr;
	}

	bpf_perf_event_handler(bpf_event_type t, uint64_t off, int pid,
			       const char *name, managed_shared_memory &,
			       bool active = false, size_t ref = 0,
			       int slot = -1)
		: type(int(t)), enabled(active),
		  data(uprobe_perf_event_data{ off, pid, slot, ref, {} })
	{
		if (slot < 0)
			shm_copy_name(std::get_if<uprobe_perf_event_data>(&data)
					      ->_module_name,
				      name);
	}
	bpf_perf_event_handler(bool ret, uint64_t offset, int pid,
			       const char *name, size_t ref,
			       managed_shared_memory &mem, int slot = -1)
		: bpf_perf_event_handler(
			  ret ? bpf_event_type::BPF_TYPE_URETPROBE :
				bpf_event_type::BPF_TYPE_UPROBE,
			  offset, pid, name, mem, false, ref, slot)
	{
	}
	bpf_perf_event_handler(bool ret, uint64_t addr, const char *name,
			       size_t ref, int slot = -1)
		: type(int(ret ? bpf_event_type::BPF_TYPE_KRETPROBE :
				 bpf_event_type::BPF_TYPE_KPROBE)),
		  data(kprobe_perf_event_data{ {}, addr, ref, slot })
	{
		if (slot < 0)
			shm_copy_name(std::get_if<kprobe_perf_event_data>(&data)
					      ->func_name,
				      name);
	}
	bpf_perf_event_handler(int pid, int32_t id, managed_shared_memory &)
		: type(int(bpf_event_type::PERF_TYPE_TRACEPOINT)),
		  data(tracepoint_perf_event_data{ pid, id })
	{
	}
	bpf_perf_event_handler(int cpu, int32_t sample, int64_t config,
			       managed_shared_memory &mem)
		: type(int(bpf_event_type::PERF_TYPE_SOFTWARE)),
		  data(std::in_place_type<software_events>, 1,
		       mem.get_segment_manager(), cpu, config, sample, mem)
	{
	}
	bpf_perf_event_handler(int t, const char *arg, int slot = -1)
		: type(t), data(custom_perf_event_data{ .long_name_idx = slot })
	{
		if (slot < 0)
			shm_copy_name(std::get_if<custom_perf_event_data>(&data)
					      ->attach_argument,
				      arg);
	}
};

} // namespace bpftime

#endif
