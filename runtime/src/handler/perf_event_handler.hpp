/* SPDX-License-Identifier: MIT
 *
 * Copyright (c) 2022, eunomia-bpf org
 * All rights reserved.
 */
#ifndef _PERF_EVENT_HANDLER
#define _PERF_EVENT_HANDLER
#include "spdlog/spdlog.h"
#include <boost/interprocess/managed_shared_memory.hpp>
#include <boost/interprocess/containers/string.hpp>
#include <boost/interprocess/containers/vector.hpp>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <boost/interprocess/allocators/allocator.hpp>
#include <boost/interprocess/smart_ptr/shared_ptr.hpp>
#include <boost/interprocess/smart_ptr/weak_ptr.hpp>
#if __linux__
#include "linux/perf_event.h"
#endif
#include "bpftime_shm.hpp"
#include "robust_shm_mutex.hpp"
#include <variant>

namespace bpftime
{

using char_allocator = boost::interprocess::allocator<
	char, boost::interprocess::managed_shared_memory::segment_manager>;
using boost_shm_string =
	boost::interprocess::basic_string<char, std::char_traits<char>,
					  char_allocator>;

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
Implementation on the perf event ring buffer

There are two pointers, data_head and data_tail. Where data_head indicates the
position the next output should be laid at, and data_tail points to the position
the next input should read

	    data_tail               data_head
	    ^                       ^
	    |                       |
+-------+-------+-------+-------+--------+
| empty | data1 | data2 | data3 | unused |
+-------+-------+-------+-------+--------+
0                                        buf_len
When the emitter (the side that produce data) wants to output something:
- check if data_head meets data_tail under the modular of buffer length
- If not reached, put an instance of perf_sample_raw at data_head, fill it with
corresponding data, and then fill the data to output. Note that the data may be
cut into two pieces, one of which will be laid at the tail, and another will be
laid at the head, if the remaining buffer space at the tail is not enough
- Add data_head with the corresponding size. modular with buf_len

The buffer is allocated once through ensure_mmap_buffer() before producers emit
and every output is serialized by software_perf_event_data::output_lock, so no
shared-memory allocation ever happens on the output path.
*/

// Vector growth must use allocate_aligned, not allocator v2's unaligned
// allocation_command. Retain the existing segment-manager offset pointer.
template <class T>
struct perf_page_allocator : boost::interprocess::allocator<
	T, boost::interprocess::managed_shared_memory::segment_manager> {
	using base = boost::interprocess::allocator<
		T, boost::interprocess::managed_shared_memory::segment_manager>;
	using base::base;
	using version = boost::interprocess::version_type<perf_page_allocator, 1>;
	template <class U> struct rebind { using other = perf_page_allocator<U>; };
	typename base::pointer allocate(typename base::size_type count)
	{
		if (count > this->max_size())
			throw boost::interprocess::bad_alloc();
		return typename base::pointer(static_cast<T *>(
			this->get_segment_manager()->allocate_aligned(
				count * sizeof(T),
				boost::interprocess::mapped_region::get_page_size())));
	}
};

struct software_perf_event_buffer {
	using segment_manager =
		boost::interprocess::managed_shared_memory::segment_manager;
	using bytes_vec_allocator = boost::interprocess::allocator<
		uint8_t,
		boost::interprocess::managed_shared_memory::segment_manager>;
	using bytes_vec =
		boost::interprocess::vector<uint8_t, bytes_vec_allocator>;
	int pagesize;
	using mapped_bytes_vec = boost::interprocess::vector<
		uint8_t, perf_page_allocator<uint8_t>>;
	static_assert(sizeof(mapped_bytes_vec) == sizeof(bytes_vec));
	static_assert(alignof(mapped_bytes_vec) == alignof(bytes_vec));
	mapped_bytes_vec mmap_buffer;

	software_perf_event_buffer(int pagesize, segment_manager *manager);
	void *ensure_mmap_buffer(size_t buffer_size);
	perf_event_mmap_page &get_header_ref();
	const perf_event_mmap_page &get_header_ref_const() const;
	// Serialize one perf record into the ring. Returns false when the
	// payload is too large or the ring cannot hold the record; in both
	// cases the ring state is left untouched.
	bool output_record(const void *buf, size_t size);
	size_t mmap_size() const;
	bool has_data() const;

    private:
	void write_wrapped(uint64_t offset, const void *src, size_t size);
};

struct software_perf_event_data {
	int cpu;
	// Field `config` of perf_event_attr
	int64_t config;
	// Field `sample_type` of perf_event_attr
	int32_t sample_type;
	// Sampling configuration from perf_event_attr (period in ns or frequency in Hz)
	uint64_t sample_period_or_freq = 0;
	bool is_freq = false;
	int target_pid = -1;
	int pagesize;
	// The single preallocated multi-producer ring. Producers write records
	// directly into it; consumers read it through the perf_event_mmap_page
	// protocol.
	software_perf_event_buffer consumer_buffer;
	// L1 recover-and-continue lock. The producer output path takes it with
	// try_lock and fails open with -EBUSY instead of blocking. A producer
	// killed mid-write never advanced data_head (the head is published with
	// one release store only after the whole record is in place), so the
	// ring is always consistent and EOWNERDEAD recovery marks the mutex
	// consistent without tainting it.
	mutable robust_shm_recovering_mutex output_lock;
	// Non-zero while ensure_mmap_buffer() is resizing the Boost SHM vector.
	// A producer dying mid-output leaves data_head untouched (safe to recover),
	// whereas a holder dying mid-resize leaves resize_in_progress != 0 so
	// subsequent callers fail open with EBUSY instead of reading a stale vector.
	std::atomic<uint32_t> resize_in_progress{ 0 };
	software_perf_event_data(
		int cpu, int64_t config, int32_t sample_type,
		boost::interprocess::managed_shared_memory &memory);
	void *ensure_mmap_buffer(size_t buffer_size);
	perf_event_mmap_page &get_header_ref();
	const perf_event_mmap_page &get_header_ref_const() const;
	int output_data(const void *buf, size_t size);
	size_t mmap_size() const;
	bool has_data() const;
};

using software_perf_event_shared_ptr = boost::interprocess::managed_shared_ptr<
	software_perf_event_data,
	boost::interprocess::managed_shared_memory::segment_manager>::type;
using software_perf_event_weak_ptr = boost::interprocess::managed_weak_ptr<
	software_perf_event_data,
	boost::interprocess::managed_shared_memory::segment_manager>::type;

struct uprobe_perf_event_data {
	uint64_t offset;
	int pid;
	size_t ref_ctr_off;
	boost_shm_string _module_name;
};

struct kprobe_perf_event_data {
	boost_shm_string func_name;
	uint64_t addr;
	size_t ref_ctr_off;
};
struct tracepoint_perf_event_data {
	int pid;
	// Tracepoint id at /sys/kernel/tracing/events/syscalls/*/id, used to
	// indicate which syscall to trace
	int32_t tracepoint_id = -1;
};

struct custom_perf_event_data {
	boost_shm_string attach_argument;
};

using perf_event_data_variant =
	std::variant<uprobe_perf_event_data, tracepoint_perf_event_data,
		     software_perf_event_shared_ptr, custom_perf_event_data,
		     kprobe_perf_event_data>;

// perf event handler
struct bpf_perf_event_handler {
	// It's an integer, since we can have custom perf event types
	int type;
	mutable bool enabled = false;
	bool is_enabled() const noexcept
	{
		return std::atomic_ref<bool>(enabled).load(
			std::memory_order_acquire);
	}
	int enable() const
	{
		std::atomic_ref<bool>(enabled).store(true,
						     std::memory_order_release);
		return 0;
	}
	int disable() const
	{
		std::atomic_ref<bool>(enabled).store(false,
						     std::memory_order_release);
		return 0;
	}

	perf_event_data_variant data;
	std::optional<software_perf_event_weak_ptr>
	try_get_software_perf_data_weak_ptr() const;

	std::optional<void *>
	try_get_software_perf_data_raw_buffer(size_t buffer_size) const;

	// attach to replace or filter self define types
	bpf_perf_event_handler(bpf_event_type type, uint64_t offset, int pid,
			       const char *module_name,
			       boost::interprocess::managed_shared_memory &mem,
			       bool default_enabled = false);

	// create uprobe/uretprobe  with new perf event attr
	bpf_perf_event_handler(bool is_retprobe, uint64_t offset, int pid,
			       const char *module_name, size_t ref_ctr_off,
			       boost::interprocess::managed_shared_memory &mem);

	// create kprobe/kretprobe
	bpf_perf_event_handler(bool is_retprobe, uint64_t addr,
			       const char *func_name, size_t ref_ctr_off,
			       boost::interprocess::managed_shared_memory &mem);
	// create tracepoint
	bpf_perf_event_handler(int pid, int32_t tracepoint_id,
			       boost::interprocess::managed_shared_memory &mem);
	// create software perf event
	bpf_perf_event_handler(int cpu, int32_t sample_type, int64_t config,
			       boost::interprocess::managed_shared_memory &mem);
	// Create custom type perf event
	bpf_perf_event_handler(int type, const char *attach_arg,
			       boost::interprocess::managed_shared_memory &mem);
};

} // namespace bpftime

#endif
