/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#if __linux__
#include "linux/perf_event.h"
#elif __APPLE__
#include "bpftime_epoll.h"
#endif
#include "spdlog/spdlog.h"
#include <bpftime_runtime_rs.h>
#include <boost/interprocess/detail/segment_manager_helper.hpp>
#include <cstring>
#include <handler/perf_event_handler.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/allocators/allocator.hpp>
#include <unistd.h>
#include <cerrno>
#include <limits>
#include <variant>

namespace bpftime
{

static constexpr size_t kPerfRecordAlignment = sizeof(uint64_t);
static constexpr size_t kMaxPerfSamplePayloadSize =
	std::numeric_limits<uint16_t>::max() - sizeof(perf_sample_raw) -
	(kPerfRecordAlignment - 1);

bpf_perf_event_handler::bpf_perf_event_handler(
	int type, const char *attach_arg,
	boost::interprocess::managed_shared_memory &mem)
	: type(type),
	  data(custom_perf_event_data{
		  .attach_argument = boost_shm_string(
			  char_allocator(mem.get_segment_manager())) })
{
	SPDLOG_DEBUG(
		"Creating custom perf event handler: type={}, attach_arg={}",
		type, attach_arg);
	std::get<custom_perf_event_data>(data).attach_argument = attach_arg;
}

// attach to replace or filter self define types
bpf_perf_event_handler::bpf_perf_event_handler(
	bpf_event_type type, uint64_t offset, int pid, const char *module_name,
	boost::interprocess::managed_shared_memory &mem, bool default_enabled)
	: type((int)type), enabled(default_enabled),
	  data(uprobe_perf_event_data{
		  .offset = offset,
		  .pid = pid,
		  ._module_name = boost_shm_string(
			  char_allocator(mem.get_segment_manager())) })
{
	std::get<uprobe_perf_event_data>(data)._module_name = module_name;
}

// create uprobe/uretprobe with new perf event attr
bpf_perf_event_handler::bpf_perf_event_handler(
	bool is_retprobe, uint64_t offset, int pid, const char *module_name,
	size_t ref_ctr_off, boost::interprocess::managed_shared_memory &mem)
	: data(uprobe_perf_event_data{
		  .offset = offset,
		  .pid = pid,
		  .ref_ctr_off = ref_ctr_off,
		  ._module_name = boost_shm_string(
			  char_allocator(mem.get_segment_manager())) })
{
	if (is_retprobe) {
		type = (int)bpf_event_type::BPF_TYPE_URETPROBE;
	} else {
		type = (int)bpf_event_type::BPF_TYPE_UPROBE;
	}
	std::get<uprobe_perf_event_data>(data)._module_name = module_name;
	SPDLOG_INFO(
		"Created uprobe/uretprobe perf event handler, module name {}, offset {:x}",
		module_name, offset);
}

bpf_perf_event_handler::bpf_perf_event_handler(
	bool is_retprobe, uint64_t addr, const char *func_name,
	size_t ref_ctr_off, boost::interprocess::managed_shared_memory &mem)
	: data(kprobe_perf_event_data{
		  .func_name = boost_shm_string(
			  char_allocator(mem.get_segment_manager())),
		  .addr = addr,
		  .ref_ctr_off = ref_ctr_off })
{
	std::get<kprobe_perf_event_data>(data).func_name = func_name;
	if (is_retprobe) {
		type = (int)bpf_event_type::BPF_TYPE_KRETPROBE;
	} else {
		type = (int)bpf_event_type::BPF_TYPE_KPROBE;
	}
	SPDLOG_INFO(
		"Created kprobe/kretprobe perf event handler, func_name {}, addr {:x}",
		func_name, addr);
}
// create tracepoint
bpf_perf_event_handler::bpf_perf_event_handler(
	int pid, int32_t tracepoint_id,
	boost::interprocess::managed_shared_memory &mem)
	: type(static_cast<int>(bpf_event_type::PERF_TYPE_TRACEPOINT)),
	  data(tracepoint_perf_event_data{ .pid = pid,
					   .tracepoint_id = tracepoint_id })
{
}

bpf_perf_event_handler::bpf_perf_event_handler(
	int cpu, int32_t sample_type, int64_t config,
	boost::interprocess::managed_shared_memory &mem)
	: type(static_cast<int>(bpf_event_type::PERF_TYPE_SOFTWARE)),
	  data(boost::interprocess::make_managed_unique_ptr(
		  mem.construct<software_perf_event_data>(
			  boost::interprocess::anonymous_instance)(
			  cpu, config, sample_type, mem),
		  mem))

{
}

software_perf_event_buffer::software_perf_event_buffer(int pagesize,
						       segment_manager *manager)
	: pagesize(pagesize), seg_mgr(manager), buf_ptr(nullptr), buf_size(0)
{
}

software_perf_event_buffer::~software_perf_event_buffer()
{
	if (buf_ptr && seg_mgr)
		seg_mgr->deallocate(buf_ptr.get());
}

const perf_event_mmap_page &
software_perf_event_buffer::get_header_ref_const() const
{
	return *reinterpret_cast<const perf_event_mmap_page *>(buf_ptr.get());
}

perf_event_mmap_page &software_perf_event_buffer::get_header_ref()
{
	return *reinterpret_cast<perf_event_mmap_page *>(buf_ptr.get());
}

bool software_perf_event_buffer::has_data() const
{
	if (buf_ptr == nullptr || mmap_size() == 0)
		return false;
	const auto &ref = get_header_ref_const();
	return bpftime_rs_perf_ring_has_data(
		reinterpret_cast<const uint64_t *>(&ref.data_head),
		reinterpret_cast<const uint64_t *>(&ref.data_tail));
}

void *software_perf_event_buffer::ensure_mmap_buffer(size_t buffer_size,
						     int *err_out)
{
	const size_t page_size = static_cast<size_t>(pagesize);
	if (buf_ptr != nullptr && buf_size > page_size) {
		if (buffer_size <= buf_size)
			return buf_ptr.get();
		// Never relocate a live mapped ring; doing so would invalidate
		// pointers already held by consumers.
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	if (buffer_size <= page_size ||
	    !std::has_single_bit(buffer_size - page_size)) {
		SPDLOG_ERROR(
			"Data size of a perf event buffer must be power of 2");
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	// Crash-safe one-time allocation: never frees an existing buffer during
	// init, so a SIGKILLed holder cannot leave a dangling pointer or cause a
	// double-free after EOWNERDEAD recovery.
	void *raw = seg_mgr ? seg_mgr->allocate_aligned(
				      buffer_size, page_size, std::nothrow) :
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
	bpftime_rs_perf_ring_init(
		reinterpret_cast<uint64_t *>(&hdr->data_offset),
		reinterpret_cast<uint64_t *>(&hdr->data_size), page_size,
		buffer_size - page_size);
	buf_size = buffer_size;
	buf_ptr = static_cast<uint8_t *>(raw);
	return raw;
}

size_t software_perf_event_buffer::mmap_size() const
{
	const size_t page_size = static_cast<size_t>(pagesize);
	return buf_size > page_size ? buf_size - page_size : 0;
}

bool software_perf_event_buffer::append_lost_record(uint64_t lost)
{
	auto &header = get_header_ref();
	return bpftime_rs_perf_ring_append_lost(
		       reinterpret_cast<uint64_t *>(&header.data_head),
		       reinterpret_cast<const uint64_t *>(&header.data_tail),
		       buf_ptr.get() + pagesize, mmap_size(), lost) == 0;
}

int software_perf_event_buffer::output_data(const void *buf, size_t size,
					    bool *dropped)
{
	SPDLOG_DEBUG("Handling perf event output data with size {}", size);
	if (dropped)
		*dropped = false;
	if (size > kMaxPerfSamplePayloadSize) {
		errno = E2BIG;
		return -1;
	}
	auto &header = get_header_ref();
	const int rc = bpftime_rs_perf_ring_append(
		reinterpret_cast<uint64_t *>(&header.data_head),
		reinterpret_cast<const uint64_t *>(&header.data_tail),
		buf_ptr.get() + pagesize, mmap_size(),
		static_cast<const uint8_t *>(buf), size);
	if (rc == -E2BIG) {
		errno = E2BIG;
		return -1;
	}
	if (rc != 0 && dropped)
		*dropped = true;
	return 0;
}

software_perf_event_data::software_perf_event_data(
	int cpu, int64_t config, int32_t sample_type,
	boost::interprocess::managed_shared_memory &memory)
	: cpu(cpu), config(config), sample_type(sample_type),
	  pagesize(getpagesize()),
	  consumer_buffer(pagesize, memory.get_segment_manager())
{
}

software_perf_event_data::~software_perf_event_data()
{
}

bool software_perf_event_data::has_data() const
{
	return buffer_ready.load(std::memory_order_acquire) &&
	       consumer_buffer.has_data();
}

const perf_event_mmap_page &
software_perf_event_data::get_header_ref_const() const
{
	return consumer_buffer.get_header_ref_const();
}

int software_perf_event_data::output_data(const void *buf, size_t size)
{
	if (size > kMaxPerfSamplePayloadSize) {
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
		lost_records.fetch_add(1, std::memory_order_relaxed);
		errno = EBUSY;
		return -1;
	}
	const uint64_t pending_lost =
		lost_records.load(std::memory_order_acquire);
	if (pending_lost > 0 &&
	    consumer_buffer.append_lost_record(pending_lost)) {
		lost_records.fetch_sub(pending_lost,
				       std::memory_order_acq_rel);
	}
	bool dropped = false;
	const int ret = consumer_buffer.output_data(buf, size, &dropped);
	if (ret == 0 && dropped)
		lost_records.fetch_add(1, std::memory_order_relaxed);
	return ret;
}

perf_event_mmap_page &software_perf_event_data::get_header_ref()
{
	return consumer_buffer.get_header_ref();
}

void *software_perf_event_data::ensure_mmap_buffer(size_t buffer_size,
						   int *err_out)
{
	if (buffer_ready.load(std::memory_order_acquire)) {
		if (buffer_size <= consumer_buffer.buf_size)
			return consumer_buffer.buf_ptr.get();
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
		if (buffer_size <= consumer_buffer.buf_size)
			return consumer_buffer.buf_ptr.get();
		if (err_out)
			*err_out = -EINVAL;
		return nullptr;
	}
	void *raw = consumer_buffer.ensure_mmap_buffer(buffer_size, err_out);
	if (raw != nullptr && consumer_buffer.mmap_size() > 0)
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

std::optional<void *>
bpf_perf_event_handler::try_get_software_perf_data_raw_buffer(
	size_t buffer_size, int *err_out) const
{
	if (auto *sw = try_get_software_perf_data()) {
		return sw->ensure_mmap_buffer(buffer_size, err_out);
	}
	return {};
}

} // namespace bpftime
