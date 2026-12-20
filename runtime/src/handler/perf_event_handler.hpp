/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _PERF_EVENT_HANDLER
#define _PERF_EVENT_HANDLER
#include "spdlog/spdlog.h"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/offset_ptr.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/smart_ptr/unique_ptr.hpp>
#if __linux__
#include "linux/perf_event.h"
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include "bpftime_shm.hpp"
#include "bpftime_runtime_rs.h"
#include "robust_shm_mutex.hpp"
#include <cerrno>
#include <cstring>
#include <new>
#include <unistd.h>
#include <variant>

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

/*
 * The data area is a power-of-two ring with monotonic data_head/data_tail.
 * Producers append aligned records and publish data_head with release
 * semantics; consumers read data_tail. The one-byte slack distinguishes full
 * from empty. Wrapped writes and lost records live in the no_std Rust core.
 */
struct software_perf_event_data {
	using segment_manager =
		boost::interprocess::managed_shared_memory::segment_manager;
	int cpu;
	int64_t config;
	int32_t sample_type;
	uint64_t sample_period_or_freq = 0;
	bool is_freq = false;
	int target_pid = -1;
	int pagesize = getpagesize();
	// Preserve the former nested buffer's alignment and page-size field.
	alignas(boost::interprocess::offset_ptr<segment_manager>)
	int buffer_pagesize = pagesize;
	boost::interprocess::offset_ptr<segment_manager> seg_mgr;
	boost::interprocess::offset_ptr<uint8_t> buf_ptr;
	size_t buf_size = 0;
	// Published once after buf_ptr initialization; a ready ring never moves.
	std::atomic<bool> buffer_ready{ false };
	std::atomic<uint64_t> lost_records{ 0 };
	// Serializes first-time allocation and concurrent producer appends.
	mutable robust_shm_recovering_mutex write_lock;

	software_perf_event_data(int cpu, int64_t config, int32_t sample_type,
				 boost::interprocess::managed_shared_memory &memory)
		: cpu(cpu), config(config), sample_type(sample_type),
		  seg_mgr(memory.get_segment_manager()) {}
	~software_perf_event_data()
	{
		if (buf_ptr && seg_mgr) seg_mgr->deallocate(buf_ptr.get());
	}
	perf_event_mmap_page &get_header_ref()
	{ return *reinterpret_cast<perf_event_mmap_page *>(buf_ptr.get()); }
	const perf_event_mmap_page &get_header_ref_const() const
	{ return *reinterpret_cast<const perf_event_mmap_page *>(buf_ptr.get()); }
	bool has_data() const
	{
		if (!buffer_ready.load(std::memory_order_acquire))
			return false;
		const auto &ref = get_header_ref_const();
		return bpftime_rs_perf_ring_has_data(
			reinterpret_cast<const uint64_t *>(&ref.data_head),
			reinterpret_cast<const uint64_t *>(&ref.data_tail));
	}
	size_t mmap_size() const
	{
		const size_t page_size = static_cast<size_t>(buffer_pagesize);
		return buffer_ready.load(std::memory_order_acquire) && buf_size > page_size ?
			buf_size - page_size : 0;
	}
	void *ensure_mmap_buffer(size_t buffer_size, int *err_out = nullptr)
	{
		const size_t page_size = static_cast<size_t>(buffer_pagesize);
		if (buffer_ready.load(std::memory_order_acquire)) {
			if (buffer_size <= buf_size)
				return buf_ptr.get();
			if (err_out)
				*err_out = -EINVAL;
			return nullptr;
		}
		robust_shm_lock_guard guard(write_lock, "perf-event buffer init");
		if (!guard.owns_lock()) {
			if (err_out)
				*err_out = -EBUSY;
			return nullptr;
		}
		if (buffer_ready.load(std::memory_order_acquire)) {
			if (buffer_size <= buf_size)
				return buf_ptr.get();
			if (err_out)
				*err_out = -EINVAL;
			return nullptr;
		}
		void *raw;
		// Reuse an allocation left by a killed initializer. Moving a live
		// ring invalidates pointers already held by consumers.
		if (buf_ptr && buf_size > page_size) {
			if (buffer_size > buf_size) {
				if (err_out)
					*err_out = -EINVAL;
				return nullptr;
			}
			raw = buf_ptr.get();
		} else {
			const int rc = bpftime_rs_perf_buf_validate(buffer_size, page_size);
			if (rc != 0) {
				SPDLOG_ERROR("Data size of a perf event buffer must be power of 2");
				if (err_out)
					*err_out = rc;
				return nullptr;
			}
			// Crash-safe one-time allocation: existing storage is never
			// freed during init, so EOWNERDEAD recovery cannot double-free.
			raw = seg_mgr ? seg_mgr->allocate_aligned(buffer_size, page_size,
								 std::nothrow) :
					nullptr;
			if (!raw) {
				SPDLOG_ERROR("Unable to allocate {}-byte perf buffer", buffer_size);
				if (err_out)
					*err_out = -ENOMEM;
				return nullptr;
			}
			std::memset(raw, 0, buffer_size);
			auto *hdr = static_cast<perf_event_mmap_page *>(raw);
			(void)bpftime_rs_perf_ring_init(
				reinterpret_cast<uint64_t *>(&hdr->data_offset),
				reinterpret_cast<uint64_t *>(&hdr->data_size), page_size,
				buffer_size - page_size);
			buf_size = buffer_size;
			buf_ptr = static_cast<uint8_t *>(raw);
		}
		if (buf_size > page_size)
			buffer_ready.store(true, std::memory_order_release);
		return raw;
	}
	int output_data(const void *buf, size_t size)
	{
		const auto *src = static_cast<const uint8_t *>(buf);
		auto *lost = reinterpret_cast<uint64_t *>(&lost_records);
		int rc = bpftime_rs_perf_buf_output(nullptr, nullptr, nullptr, 0,
						lost, src, size);
		if (rc != -E2BIG && buffer_ready.load(std::memory_order_acquire)) {
			// Brief peer appends retry in userspace; a stopped peer yields EBUSY.
			robust_shm_trylock_guard guard(write_lock, 128);
			if (!guard.owns_lock()) {
				lost_records.fetch_add(1, std::memory_order_relaxed);
				errno = EBUSY;
				return -1;
			}
			auto &header = get_header_ref();
			rc = bpftime_rs_perf_buf_output(
				reinterpret_cast<uint64_t *>(&header.data_head),
				reinterpret_cast<const uint64_t *>(&header.data_tail),
				buf_ptr.get() + buffer_pagesize, buf_size - buffer_pagesize, lost, src, size);
		}
		if (rc == -E2BIG) {
			errno = E2BIG;
			return -1;
		}
		return 0;
	}
	uint64_t pending_lost_records() const noexcept
	{
		return lost_records.load(std::memory_order_relaxed);
	}
};

using software_perf_event_unique_ptr = boost::interprocess::managed_unique_ptr<
	software_perf_event_data,
	boost::interprocess::managed_shared_memory>::type;

struct uprobe_perf_event_data {
	uint64_t offset;
	int pid;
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
	// Tracepoint id at /sys/kernel/tracing/events/syscalls/*/id, used to
	// indicate which syscall to trace
	int32_t tracepoint_id = -1;
};

struct custom_perf_event_data {
	// Same inline/pool split as kprobe_perf_event_data.
	char attach_argument[BPFTIME_ATTACH_ARG_LEN] = {};
	int32_t long_name_idx = -1;
};

using perf_event_data_variant =
	std::variant<uprobe_perf_event_data, tracepoint_perf_event_data,
		     software_perf_event_unique_ptr, custom_perf_event_data,
		     kprobe_perf_event_data>;

// perf event handler
struct bpf_perf_event_handler {
	// It's an integer, since we can have custom perf event types
	int type;
	mutable bool enabled = false;
	bool is_enabled() const noexcept
	{ return std::atomic_ref<bool>(enabled).load(std::memory_order_acquire); }
	int enable() const
	{ std::atomic_ref<bool>(enabled).store(true, std::memory_order_release); return 0; }
	int disable() const
	{ std::atomic_ref<bool>(enabled).store(false, std::memory_order_release); return 0; }

	perf_event_data_variant data;
	software_perf_event_data *try_get_software_perf_data() const
	{
		const auto *ptr = std::get_if<software_perf_event_unique_ptr>(&data);
		return ptr ? ptr->get().get() : nullptr;
	}
	std::optional<void *> try_get_software_perf_data_raw_buffer(
		size_t buffer_size, int *err_out = nullptr) const
	{
		if (auto *sw = try_get_software_perf_data())
			return sw->ensure_mmap_buffer(buffer_size, err_out);
		return {};
	}
	bpf_perf_event_handler(bpf_event_type type, uint64_t offset, int pid,
			       const char *module_name,
			       boost::interprocess::managed_shared_memory &,
			       bool default_enabled = false)
		: type(static_cast<int>(type)), enabled(default_enabled),
		  data(uprobe_perf_event_data{ .offset = offset, .pid = pid })
	{
		shm_copy_name(std::get<uprobe_perf_event_data>(data)._module_name, module_name);
	}
	bpf_perf_event_handler(bool is_retprobe, uint64_t offset, int pid,
			       const char *module_name, size_t ref_ctr_off,
			       boost::interprocess::managed_shared_memory &)
		: data(uprobe_perf_event_data{ .offset = offset, .pid = pid,
					      .ref_ctr_off = ref_ctr_off })
	{
		type = static_cast<int>(is_retprobe ? bpf_event_type::BPF_TYPE_URETPROBE :
						     bpf_event_type::BPF_TYPE_UPROBE);
		shm_copy_name(std::get<uprobe_perf_event_data>(data)._module_name, module_name);
		SPDLOG_INFO("Created uprobe/uretprobe perf event handler, module name {}, offset {:x}",
			    module_name, offset);
	}
	bpf_perf_event_handler(bool is_retprobe, uint64_t addr,
			       const char *func_name, size_t ref_ctr_off,
			       boost::interprocess::managed_shared_memory &,
			       int long_name_idx = -1)
		: data(kprobe_perf_event_data{ .addr = addr, .ref_ctr_off = ref_ctr_off })
	{
		auto &kp = std::get<kprobe_perf_event_data>(data);
		kp.long_name_idx = long_name_idx;
		if (long_name_idx < 0)
			shm_copy_name(kp.func_name, func_name);
		type = static_cast<int>(is_retprobe ? bpf_event_type::BPF_TYPE_KRETPROBE :
						     bpf_event_type::BPF_TYPE_KPROBE);
		SPDLOG_INFO("Created kprobe/kretprobe perf event handler, func_name {}, addr {:x}",
			    func_name, addr);
	}
	bpf_perf_event_handler(int pid, int32_t tracepoint_id,
			       boost::interprocess::managed_shared_memory &)
		: type(static_cast<int>(bpf_event_type::PERF_TYPE_TRACEPOINT)),
		  data(tracepoint_perf_event_data{ .pid = pid, .tracepoint_id = tracepoint_id }) {}
	bpf_perf_event_handler(int cpu, int32_t sample_type, int64_t config,
			       boost::interprocess::managed_shared_memory &mem)
		: type(static_cast<int>(bpf_event_type::PERF_TYPE_SOFTWARE)),
		  data(boost::interprocess::make_managed_unique_ptr(
			  mem.construct<software_perf_event_data>(
				  boost::interprocess::anonymous_instance)(cpu, config,
									   sample_type, mem),
			  mem)) {}
	bpf_perf_event_handler(int type, const char *attach_arg,
			       boost::interprocess::managed_shared_memory &,
			       int long_name_idx = -1)
		: type(type), data(custom_perf_event_data{})
	{
		SPDLOG_DEBUG("Creating custom perf event handler: type={}, attach_arg={}",
			     type, attach_arg);
		auto &cd = std::get<custom_perf_event_data>(data);
		cd.long_name_idx = long_name_idx;
		if (long_name_idx < 0)
			shm_copy_name(cd.attach_argument, attach_arg);
	}
};

} // namespace bpftime

#endif
