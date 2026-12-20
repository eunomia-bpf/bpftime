/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#include <handler/perf_event_handler.hpp>
#include "spdlog/spdlog.h"
#include <bpftime_runtime_rs.h>
#include <cstring>
#include <unistd.h>
#include <cerrno>
#include <new>
#include <variant>

namespace bpftime
{

bpf_perf_event_handler::bpf_perf_event_handler(
	int type, const char *attach_arg,
	boost::interprocess::managed_shared_memory &mem, int long_name_idx)
	: type(type),
	  data(custom_perf_event_data{ .long_name_idx = long_name_idx })
{
	SPDLOG_DEBUG(
		"Creating custom perf event handler: type={}, attach_arg={}",
		type, attach_arg);
	if (long_name_idx < 0)
		shm_copy_name(std::get_if<custom_perf_event_data>(&data)
				      ->attach_argument,
			      attach_arg);
}

// attach to replace or filter self define types
bpf_perf_event_handler::bpf_perf_event_handler(
	bpf_event_type type, uint64_t offset, int pid, const char *module_name,
	boost::interprocess::managed_shared_memory &mem, bool default_enabled)
	: type((int)type), enabled(default_enabled),
	  data(uprobe_perf_event_data{ .offset = offset, .pid = pid })
{
	shm_copy_name(std::get_if<uprobe_perf_event_data>(&data)->_module_name,
		      module_name);
}

// create uprobe/uretprobe with new perf event attr
bpf_perf_event_handler::bpf_perf_event_handler(
	bool is_retprobe, uint64_t offset, int pid, const char *module_name,
	size_t ref_ctr_off, boost::interprocess::managed_shared_memory &mem)
	: bpf_perf_event_handler(is_retprobe ?
					 bpf_event_type::BPF_TYPE_URETPROBE :
					 bpf_event_type::BPF_TYPE_UPROBE,
				 offset, pid, module_name, mem)
{
	std::get_if<uprobe_perf_event_data>(&data)->ref_ctr_off = ref_ctr_off;
	SPDLOG_INFO(
		"Created uprobe/uretprobe perf event handler, module name {}, offset {:x}",
		module_name, offset);
}

bpf_perf_event_handler::bpf_perf_event_handler(
	bool is_retprobe, uint64_t addr, const char *func_name,
	size_t ref_ctr_off, boost::interprocess::managed_shared_memory &mem,
	int long_name_idx)
	: type((int)(is_retprobe ? bpf_event_type::BPF_TYPE_KRETPROBE :
				   bpf_event_type::BPF_TYPE_KPROBE)),
	  data(kprobe_perf_event_data{ .addr = addr,
				       .ref_ctr_off = ref_ctr_off,
				       .long_name_idx = long_name_idx })
{
	if (long_name_idx < 0)
		shm_copy_name(
			std::get_if<kprobe_perf_event_data>(&data)->func_name,
			func_name);
	SPDLOG_INFO(
		"Created kprobe/kretprobe perf event handler, func_name {}, addr {:x}",
		func_name, addr);
}
// create tracepoint
bpf_perf_event_handler::bpf_perf_event_handler(
	int pid, int32_t tracepoint_id,
	boost::interprocess::managed_shared_memory &mem)
	: type((int)bpf_event_type::PERF_TYPE_TRACEPOINT),
	  data(tracepoint_perf_event_data{ .pid = pid,
					   .tracepoint_id = tracepoint_id })
{
}

bpf_perf_event_handler::bpf_perf_event_handler(
	int cpu, int32_t sample_type, int64_t config,
	boost::interprocess::managed_shared_memory &mem)
	: type((int)bpf_event_type::PERF_TYPE_SOFTWARE),
	  data(boost::interprocess::make_managed_unique_ptr(
		  mem.construct<software_perf_event_data>(
			  boost::interprocess::anonymous_instance)(
			  cpu, config, sample_type, mem),
		  mem))
{
}

software_perf_event_buffer::software_perf_event_buffer(int pagesize,
						       segment_manager *manager)
	: pagesize(pagesize), seg_mgr(manager)
{
}

software_perf_event_buffer::~software_perf_event_buffer()
{
	if (buf_ptr && seg_mgr)
		seg_mgr->deallocate(buf_ptr.get());
}

void *software_perf_event_buffer::ensure_mmap_buffer(size_t buffer_size,
						     int *err_out)
{
	const bool mapped = buf_ptr && mmap_size();
	if (!bpftime_rs_perf_ring_valid(pagesize, buffer_size,
					mapped ? buf_size : 0)) {
		if (!mapped)
			SPDLOG_ERROR(
				"Data size of a perf event buffer must be power of 2");
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	if (mapped)
		return buf_ptr.get();
	// Crash-safe one-time allocation: never frees an existing buffer during
	// init, so a SIGKILLed holder cannot leave a dangling pointer or cause
	// a double-free after EOWNERDEAD recovery.
	void *raw = seg_mgr ? seg_mgr->allocate_aligned(buffer_size, pagesize,
							std::nothrow) :
			      nullptr;
	if (raw == nullptr) {
		SPDLOG_ERROR("Unable to allocate {}-byte perf buffer",
			     buffer_size);
		if (err_out)
			*err_out = -ENOMEM;
		return nullptr;
	}
	std::memset(raw, 0, buffer_size);
	auto *hdr = static_cast<perf_event_mmap_page *>(raw);
	// Geometry is published through the no_std Rust core so the data area
	// matches the protocol its append functions assume.
	(void)bpftime_rs_perf_ring_init(
		reinterpret_cast<uint64_t *>(&hdr->data_offset),
		reinterpret_cast<uint64_t *>(&hdr->data_size), pagesize,
		buffer_size - pagesize);
	buf_size = buffer_size;
	buf_ptr = static_cast<uint8_t *>(raw);
	return raw;
}

software_perf_event_data::software_perf_event_data(
	int cpu, int64_t config, int32_t sample_type,
	boost::interprocess::managed_shared_memory &memory)
	: cpu(cpu), config(config), sample_type(sample_type),
	  pagesize(getpagesize()),
	  consumer_buffer(pagesize, memory.get_segment_manager())
{
}

bool software_perf_event_data::has_data() const
{
	if (!buffer_ready.load(std::memory_order_acquire))
		return false;
	const auto &ref = consumer_buffer.get_header_ref();
	return bpftime_rs_perf_ring_has_data(
		       reinterpret_cast<const uint64_t *>(&ref.data_head),
		       reinterpret_cast<const uint64_t *>(&ref.data_tail)) != 0;
}

int software_perf_event_data::output_data(const void *buf, size_t size)
{
	// Reserve the raw prefix and alignment slack before testing readiness.
	if (size > UINT16_MAX - sizeof(perf_sample_raw) - 7) {
		errno = E2BIG;
		return -1;
	}
	if (!buffer_ready.load(std::memory_order_acquire))
		return 0;
	// Bounded non-blocking retry absorbs brief (~40 ns) peer appends when
	// threads share a ring while still returning -EBUSY within microseconds
	// if a peer is SIGSTOP'd.
	constexpr unsigned kProducerTryLockAttempts = 128;
	robust_shm_trylock_guard guard(write_lock, kProducerTryLockAttempts);
	if (!guard.owns_lock()) {
		std::atomic_ref(lost_records)
			.fetch_add(1, std::memory_order_relaxed);
		errno = EBUSY;
		return -1;
	}
	auto &header = consumer_buffer.get_header_ref();
	return bpftime_rs_perf_ring_output(
		reinterpret_cast<uint64_t *>(&header.data_head),
		reinterpret_cast<const uint64_t *>(&header.data_tail),
		consumer_buffer.buf_ptr.get() + consumer_buffer.pagesize,
		consumer_buffer.mmap_size(), &lost_records, buf, size);
}

void *software_perf_event_data::ensure_mmap_buffer(size_t buffer_size,
						   int *err_out)
{
	if (buffer_ready.load(std::memory_order_acquire))
		return consumer_buffer.ensure_mmap_buffer(buffer_size, err_out);
	robust_shm_lock_guard guard(write_lock, "perf-event buffer init");
	if (!guard.owns_lock()) {
		if (err_out)
			*err_out = -EBUSY;
		return nullptr;
	}
	void *raw = consumer_buffer.ensure_mmap_buffer(buffer_size, err_out);
	if (raw)
		buffer_ready.store(true, std::memory_order_release);
	return raw;
}

size_t software_perf_event_data::mmap_size() const
{
	return buffer_ready.load(std::memory_order_acquire) ?
		       consumer_buffer.mmap_size() :
		       0;
}

software_perf_event_data *
bpf_perf_event_handler::try_get_software_perf_data() const
{
	const auto *ptr = std::get_if<software_perf_event_unique_ptr>(&data);
	return ptr ? ptr->get().get() : nullptr;
}

} // namespace bpftime
