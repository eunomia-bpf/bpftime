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
#include <bit>
#include <boost/interprocess/detail/segment_manager_helper.hpp>
#include <cstring>
#include <handler/perf_event_handler.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/allocators/allocator.hpp>
#include <unistd.h>
#include <cerrno>
#include <limits>
#include <new>
#include <variant>

namespace bpftime
{

template <typename T>
static inline uint64_t smp_load_acquire_u64(const T *p) noexcept
{
	return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}

template <typename T>
static inline void smp_store_release_u64(T *p, uint64_t v) noexcept
{
	__atomic_store_n(p, static_cast<T>(v), __ATOMIC_RELEASE);
}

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
	auto &ref = get_header_ref_const();
	return smp_load_acquire_u64(&ref.data_tail) !=
	       smp_load_acquire_u64(&ref.data_head);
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
	hdr->data_offset = static_cast<uint64_t>(page_size);
	hdr->data_size = buffer_size - page_size;
	buf_size = buffer_size;
	buf_ptr = static_cast<uint8_t *>(raw);
	return raw;
}

size_t software_perf_event_buffer::mmap_size() const
{
	const size_t page_size = static_cast<size_t>(pagesize);
	return buf_size > page_size ? buf_size - page_size : 0;
}

bool software_perf_event_buffer::append_record_parts(const void *first,
						     size_t first_size,
						     const void *second,
						     size_t second_size,
						     size_t padding_size)
{
	if (second_size > std::numeric_limits<size_t>::max() - first_size ||
	    padding_size > std::numeric_limits<size_t>::max() - first_size -
				   second_size) {
		return false;
	}
	const size_t record_size = first_size + second_size + padding_size;
	if (mmap_size() == 0 || record_size > mmap_size()) {
		return false;
	}
	auto &header = get_header_ref();
	uint64_t data_head = smp_load_acquire_u64(&header.data_head);
	uint64_t data_tail = smp_load_acquire_u64(&header.data_tail);
	const uint64_t used_size = data_head - data_tail;
	if (data_head < data_tail || used_size >= mmap_size()) {
		SPDLOG_DEBUG(
			"Dropping perf record with invalid ring state: head {}, tail {}, ring size {}",
			data_head, data_tail, mmap_size());
		return false;
	}
	const size_t available_size = mmap_size() - used_size;
	// Keep one byte empty so head == tail only represents an empty buffer.
	if (available_size <= record_size) {
		SPDLOG_DEBUG(
			"Dropping perf record with size {}, available_size {}",
			record_size, available_size);
		return false;
	}

	write_wrapped(data_head, first, first_size);
	if (second_size > 0) {
		write_wrapped(data_head + first_size, second, second_size);
	}
	uint64_t new_head = data_head + record_size;
	smp_store_release_u64(&header.data_head, new_head);
	SPDLOG_DEBUG(
		"Perf record of size {} outputed at head {}; new_head={} addr={:x}; available_size={}",
		record_size, data_head, new_head,
		(uintptr_t)(buf_ptr.get() + pagesize +
			    (data_head & (mmap_size() - 1))),
		available_size);
	return true;
}

static constexpr size_t kPerfRecordAlignment = sizeof(uint64_t);
static constexpr size_t kMaxPerfSamplePayloadSize =
	std::numeric_limits<uint16_t>::max() - sizeof(perf_sample_raw) -
	(kPerfRecordAlignment - 1);

bool software_perf_event_buffer::append_lost_record(uint64_t lost)
{
	perf_sample_lost record{};
	record.header.type = PERF_RECORD_LOST;
	record.header.misc = 0;
	record.header.size = sizeof(record);
	record.id = 0;
	record.lost = lost;
	record.sample_id = 0;
	return append_record_parts(&record, sizeof(record), nullptr, 0);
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
	const size_t record_size =
		(sizeof(perf_sample_raw) + size + kPerfRecordAlignment - 1) &
		~(kPerfRecordAlignment - 1);
	perf_sample_raw header;
	header.header.type = PERF_RECORD_SAMPLE;
	header.header.size = record_size;
	header.header.misc = 0;
	header.size = record_size - sizeof(header);

	if (!append_record_parts(&header, sizeof(header), buf, size,
				 header.size - size) &&
	    dropped) {
		*dropped = true;
	}
	return 0;
}

void software_perf_event_buffer::write_wrapped(uint64_t offset, const void *src,
					       size_t size)
{
	uint8_t *base_addr = buf_ptr.get() + pagesize;
	uint8_t *copy_start = base_addr + (offset & (mmap_size() - 1));
	if (size + copy_start <= base_addr + mmap_size()) {
		memcpy(copy_start, src, size);
	} else {
		size_t len_first = base_addr + mmap_size() - copy_start;
		size_t len_second = size - len_first;
		memcpy(copy_start, src, len_first);
		memcpy(base_addr, (const uint8_t *)src + len_first, len_second);
	}
}

void software_perf_event_buffer::read_wrapped(uint64_t offset, void *dst,
					      size_t size) const
{
	const size_t ring_size = mmap_size();
	const auto *base = (const uint8_t *)buf_ptr.get() + pagesize;
	const auto *src = base + (offset & (ring_size - 1));
	const size_t tail = static_cast<size_t>(base + ring_size - src);
	if (size <= tail) {
		memcpy(dst, src, size);
		return;
	}
	memcpy(dst, src, tail);
	memcpy((uint8_t *)dst + tail, base, size - tail);
}

int software_perf_event_buffer::drain_next(void *dst, size_t cap, size_t *len)
{
	if (len)
		*len = 0;
	if (!dst && cap > 0)
		return -EINVAL;
	const size_t ring_size = mmap_size();
	if (ring_size == 0)
		return 0;
	auto &header = get_header_ref();
	const uint64_t tail = smp_load_acquire_u64(&header.data_tail);
	const uint64_t head = smp_load_acquire_u64(&header.data_head);
	if (tail == head)
		return 0;
	if (head < tail || head - tail > ring_size) {
		smp_store_release_u64(&header.data_tail, head);
		return -EIO;
	}
	const uint64_t avail = head - tail;
	if (avail < sizeof(perf_event_header))
		return 0;
	perf_event_header rec;
	read_wrapped(tail, &rec, sizeof(rec));
	if (rec.size < sizeof(rec) || rec.size > ring_size) {
		smp_store_release_u64(&header.data_tail, head);
		return -EIO;
	}
	if (rec.size > avail)
		return 0;
	if (len)
		*len = rec.size;
	if (cap < rec.size)
		return -ENOSPC;
	read_wrapped(tail, dst, rec.size);
	smp_store_release_u64(&header.data_tail, tail + rec.size);
	return 1;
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

int software_perf_event_data::drain_next(void *dst, size_t cap, size_t *len)
{
	if (len)
		*len = 0;
	if (!dst && cap > 0)
		return -EINVAL;
	// Once published the ring never relocates (growth fails with -EINVAL),
	// so draining is lock-free like has_data()/mmap_size().
	if (!buffer_ready.load(std::memory_order_acquire))
		return 0;
	return consumer_buffer.drain_next(dst, cap, len);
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
