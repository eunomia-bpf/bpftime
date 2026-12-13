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
#include <boost/interprocess/smart_ptr/shared_ptr.hpp>
#include <cstring>
#include <handler/perf_event_handler.hpp>
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/allocators/allocator.hpp>
#include <unistd.h>
#include <cerrno>
#include <exception>
#include <limits>
#include <variant>

#pragma GCC diagnostic ignored "-Wstrict-aliasing"

#define READ_ONCE_U64(x) (*(volatile uint64_t *)&x)
#define WRITE_ONCE_U64(x, v) (*(volatile uint64_t *)&x) = (v)

#if defined(__x86_64__)
#define barrier() asm volatile("" ::: "memory")
#define smp_store_release_u64(p, v)                                            \
	do {                                                                   \
		barrier();                                                     \
		WRITE_ONCE_U64(*p, v);                                         \
	} while (0)

#define smp_load_acquire_u64(p)                                                \
	({                                                                     \
		uint64_t ___p = READ_ONCE_U64(*p);                             \
		barrier();                                                     \
		___p;                                                          \
	})
#elif defined(__aarch64__)
// https://github.com/torvalds/linux/blob/master/tools/arch/arm64/include/asm/barrier.h
#define smp_store_release_u64(p, v)                                            \
	do {                                                                   \
		asm volatile("stlr %1, %0" : "=Q"(*p) : "r"(v) : "memory");    \
	} while (0)
#define smp_load_acquire_u64(p)                                                \
	({                                                                     \
		uint64_t ___p;                                                 \
		asm volatile("ldar %0, %1" : "=r"(___p) : "Q"(*p) : "memory"); \
		___p;                                                          \
	})
#elif defined(__riscv)
#define smp_store_release_u64(p, v)                                            \
	do {                                                                   \
		asm volatile("fence rw,w" ::: "memory");                       \
		WRITE_ONCE_U64(*p, v);                                         \
	} while (0)
#define smp_load_acquire_u64(p)                                                \
	({                                                                     \
		uint64_t ___p = READ_ONCE_U64(*p);                             \
		asm volatile("fence r,rw" ::: "memory");                       \
		___p;                                                          \
	})
#else
#error Unsupported architecture
#endif

namespace bpftime
{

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
	  data(boost::interprocess::make_managed_shared_ptr(
		  mem.construct<software_perf_event_data>(
			  boost::interprocess::anonymous_instance)(
			  cpu, config, sample_type, mem),
		  mem))

{
}

[[maybe_unused]] static inline int popcnt(uint64_t x)
{
	int ret = 0;
	while (x) {
		ret += (x & 1);
		x >>= 1;
	}
	return ret;
}

software_perf_event_buffer::software_perf_event_buffer(
	int pagesize, segment_manager *manager)
	: pagesize(pagesize), mmap_buffer(pagesize, manager)
{
	perf_event_mmap_page &perf_header = get_header_ref();
	perf_header.data_offset = pagesize;
	perf_header.data_head = perf_header.data_tail = 0;
	perf_header.data_size = 0;
}

const perf_event_mmap_page &
software_perf_event_buffer::get_header_ref_const() const
{
	return *(perf_event_mmap_page *)(uintptr_t)(mmap_buffer.data());
}

perf_event_mmap_page &software_perf_event_buffer::get_header_ref()
{
	return *(perf_event_mmap_page *)(uintptr_t)(mmap_buffer.data());
}

bool software_perf_event_buffer::has_data() const
{
	auto &ref = get_header_ref_const();
	return smp_load_acquire_u64(&ref.data_tail) !=
	       smp_load_acquire_u64(&ref.data_head);
}

void *software_perf_event_buffer::ensure_mmap_buffer(size_t buffer_size)
{
	const size_t page_size = static_cast<size_t>(pagesize);
	if (buffer_size > mmap_buffer.size()) {
		if (buffer_size < page_size ||
		    popcnt(buffer_size - page_size) != 1) {
			SPDLOG_ERROR(
				"Data size of a perf event buffer must be power of 2");
			errno = EINVAL;
			return nullptr;
		}
		SPDLOG_DEBUG("Expanding mmap buffer size to {}", buffer_size);
		auto report_allocation_failure = [&](const std::exception
							     &error) {
			SPDLOG_ERROR(
				"Unable to allocate {}-byte perf buffer: {}",
				buffer_size, error.what());
			errno = ENOMEM;
			return nullptr;
		};
		try {
			mmap_buffer.resize(buffer_size);
		} catch (const std::exception &e) {
			return report_allocation_failure(e);
		}
		// Update data size in the mmap header
		get_header_ref().data_size = buffer_size - page_size;
	}
	return mmap_buffer.data();
}

size_t software_perf_event_buffer::mmap_size() const
{
	return mmap_buffer.size() - pagesize;
}

void software_perf_event_buffer::write_wrapped(uint64_t offset,
						const void *src, size_t size)
{
	uint8_t *base_addr = (uint8_t *)mmap_buffer.data() + pagesize;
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

bool software_perf_event_buffer::output_record(const void *buf, size_t size)
{
	constexpr size_t alignment = sizeof(uint64_t);
	if (size > std::numeric_limits<uint16_t>::max() -
			   sizeof(perf_sample_raw) - (alignment - 1)) {
		return false;
	}
	const size_t record_size =
		(sizeof(perf_sample_raw) + size + alignment - 1) &
		~(alignment - 1);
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
	// Keep one byte empty so head == tail only represents an empty buffer.
	if (mmap_size() - used_size <= record_size) {
		SPDLOG_DEBUG(
			"Dropping perf record with size {}, available_size {}",
			record_size, mmap_size() - used_size);
		return false;
	}

	perf_sample_raw sample_header;
	sample_header.header.type = PERF_RECORD_SAMPLE;
	sample_header.header.size = record_size;
	sample_header.header.misc = 0;
	sample_header.size = record_size - sizeof(sample_header);

	write_wrapped(data_head, &sample_header, sizeof(sample_header));
	if (size > 0)
		write_wrapped(data_head + sizeof(sample_header), buf, size);
	// Publish the record only after every byte is in place. A producer
	// killed before this store leaves data_head untouched and the ring
	// fully intact, which is what makes dead-owner lock recovery safe.
	smp_store_release_u64(&header.data_head, data_head + record_size);
	SPDLOG_DEBUG(
		"Perf record of size {} output at head {}; new_head={} addr={:x}",
		record_size, data_head, data_head + record_size,
		(uintptr_t)((uint8_t *)mmap_buffer.data() + pagesize +
			     (data_head & (mmap_size() - 1))));
	return true;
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
	robust_shm_trylock_guard guard(output_lock);
	if (!guard.owns_lock() ||
	    resize_in_progress.load(std::memory_order_acquire) != 0)
		return false;
	return consumer_buffer.has_data();
}

const perf_event_mmap_page &
software_perf_event_data::get_header_ref_const() const
{
	return consumer_buffer.get_header_ref_const();
}

int software_perf_event_data::output_data(const void *buf, size_t size)
{
	SPDLOG_DEBUG("Handling perf event output data with size {}", size);
	constexpr size_t alignment = sizeof(uint64_t);
	if (size > std::numeric_limits<uint16_t>::max() -
			   sizeof(perf_sample_raw) - (alignment - 1)) {
		errno = E2BIG;
		return -1;
	}
	// Never block on the hot path: a contended lock drops this one sample
	// and the trylock skip counter records the loss.
	robust_shm_trylock_guard guard(output_lock);
	if (!guard.owns_lock()) {
		errno = EBUSY;
		return -1;
	}
	if (resize_in_progress.load(std::memory_order_acquire) != 0) {
		shm_trylock_skips.fetch_add(1, std::memory_order_relaxed);
		errno = EBUSY;
		return -1;
	}
	// A full ring drops the sample without failing the host call, matching
	// the previous per-thread shard behavior.
	consumer_buffer.output_record(buf, size);
	return 0;
}

perf_event_mmap_page &software_perf_event_data::get_header_ref()
{
	return consumer_buffer.get_header_ref();
}

void *software_perf_event_data::ensure_mmap_buffer(size_t buffer_size)
{
	// Control-plane path: block until the lock is acquired, recovering a
	// dead owner. Recovery is safe because a dead producer never published
	// a partial record.
	robust_shm_lock_guard guard(output_lock, "perf-event ring resize");
	if (!guard.owns_lock() ||
	    resize_in_progress.load(std::memory_order_acquire) != 0) {
		errno = EBUSY;
		return nullptr;
	}
	if (buffer_size <= consumer_buffer.mmap_buffer.size())
		return consumer_buffer.mmap_buffer.data();
	resize_in_progress.store(1, std::memory_order_release);
	void *res = consumer_buffer.ensure_mmap_buffer(buffer_size);
	resize_in_progress.store(0, std::memory_order_release);
	return res;
}

size_t software_perf_event_data::mmap_size() const
{
	return consumer_buffer.mmap_size();
}

std::optional<software_perf_event_weak_ptr>
bpf_perf_event_handler::try_get_software_perf_data_weak_ptr() const
{
	if (std::holds_alternative<software_perf_event_shared_ptr>(data)) {
		return software_perf_event_weak_ptr(
			std::get<software_perf_event_shared_ptr>(data));
	} else {
		return {};
	}
}

std::optional<void *>
bpf_perf_event_handler::try_get_software_perf_data_raw_buffer(
	size_t buffer_size) const
{
	if (std::holds_alternative<software_perf_event_shared_ptr>(data)) {
		return std::get<software_perf_event_shared_ptr>(data)
			->ensure_mmap_buffer(buffer_size);
	} else {
		return {};
	}
}

} // namespace bpftime
